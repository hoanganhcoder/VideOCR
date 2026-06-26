from __future__ import annotations

import concurrent.futures
import os
import queue
import shutil
import threading
import time
from typing import Any, cast

import av
import fast_ssim  # type: ignore
import numpy as np

from . import utils
from .models import PredictedFrames, PredictedSubtitle
from .pyav_adapter import Capture, get_video_properties


class Video:
    path: str
    lang: str
    use_fullframe: bool
    post_processing: bool
    det_model_dir: str
    rec_model_dir: str
    cls_model_dir: str
    duration_ms: int
    height: int
    width: int
    pred_frames_zone1: list[PredictedFrames]
    pred_frames_zone2: list[PredictedFrames]
    pred_subs: list[PredictedSubtitle]
    validated_zones: list[dict[str, Any]]
    frame_timestamps: dict[int, float]
    start_time_offset_ms: float
    avg_frame_duration_ms: float

    def __init__(self, path: str, det_model_dir: str, rec_model_dir: str, cls_model_dir: str) -> None:
        self.path = path
        self.det_model_dir = det_model_dir
        self.rec_model_dir = rec_model_dir
        self.cls_model_dir = cls_model_dir
        self.frame_timestamps = {}
        self.start_time_offset_ms = 0.0
        self.avg_frame_duration_ms = 0.0

        props = get_video_properties(self.path)
        self.height = props['height']
        self.width = props['width']
        self.duration_ms = props['duration_ms']
        self.start_time_offset_ms = props['start_time_offset_ms']

    def run_ocr(self, lang: str, use_angle_cls: bool, time_start: str, time_end: str, conf_threshold: int,
                use_fullframe: bool, brightness_threshold: int | None, ssim_threshold: int, subtitle_position: str, frames_to_skip: int,
                crop_zones: list[dict[str, int]], ocr_image_max_width: int, normalize_to_simplified_chinese: bool) -> None:
        conf_threshold_ratio = conf_threshold / 100
        ssim_threshold_ratio = ssim_threshold / 100
        self.lang = lang
        self.use_fullframe = use_fullframe
        self.validated_zones = []
        self.pred_frames_zone1 = []
        self.pred_frames_zone2 = []

        user_start_ms = 0.0
        if time_start:
            user_start_ms = utils.get_ms_from_time_str(time_start)

        target_start_ms = user_start_ms + self.start_time_offset_ms

        target_end_ms = None
        target_end_str = "Unknown"

        if time_end:
            user_end_ms = utils.get_ms_from_time_str(time_end)
            target_end_ms = user_end_ms + self.start_time_offset_ms
            target_end_str = utils.get_srt_timestamp_from_ms(user_end_ms).split(',')[0]
        elif self.duration_ms > 0:
            target_end_str = utils.get_srt_timestamp_from_ms(self.duration_ms).split(',')[0]

        for zone in crop_zones:
            if zone['y'] >= self.height:
                raise ValueError(f"Crop Y position ({zone['y']}) is outside video height ({self.height}).")
            if zone['x'] >= self.width:
                raise ValueError(f"Crop X position ({zone['x']}) is outside video width ({self.width}).")

            if zone['y'] + zone['height'] > self.height:
                print(f"Warning: Crop area extends out of bounds (crop_y + crop_height > video height ({self.height})). The crop area will be clipped.", flush=True)
            if zone['x'] + zone['width'] > self.width:
                print(f"Warning: Crop area extends out of bounds (crop_x + crop_width > video width ({self.width})). The crop area will be clipped.", flush=True)

            self.validated_zones.append({
                'x_start': zone['x'],
                'y_start': zone['y'],
                'x_end': zone['x'] + zone['width'],
                'y_end': zone['y'] + zone['height'],
                'midpoint_y': zone['y'] + (zone['height'] / 2)
            })

        # Handle full frame and fallback scenarios by injecting them as standard zones
        if self.use_fullframe:
            # Overwrite any user zones with a single full-frame zone
            self.validated_zones = [{
                'x_start': 0,
                'y_start': 0,
                'x_end': self.width,
                'y_end': self.height,
                'midpoint_y': self.height / 2
            }]
        elif not self.validated_zones:
            # Default to bottom third if no zones were provided
            self.validated_zones.append({
                'x_start': 0,
                'y_start': 2 * self.height // 3,
                'x_end': self.width,
                'y_end': self.height,
                'midpoint_y': (2 * self.height // 3) + (self.height // 6)
            })

        # Pre-calculate FFmpeg crop and scale strings for all zones
        for val_zone in self.validated_zones:
            crop_w = max(2, (min(self.width, val_zone['x_end']) - max(0, val_zone['x_start'])) & ~1)
            crop_h = max(2, (min(self.height, val_zone['y_end']) - max(0, val_zone['y_start'])) & ~1)
            crop_x = max(0, val_zone['x_start']) & ~1
            crop_y = max(0, val_zone['y_start']) & ~1

            # Resize image
            MIN_SIDE = 64
            scale_ratio = 1.0
            if ocr_image_max_width and crop_w > ocr_image_max_width:
                scale_ratio = ocr_image_max_width / crop_w

            min_required_ratio = MIN_SIDE / min(crop_w, crop_h)
            if scale_ratio < min_required_ratio:
                scale_ratio = min_required_ratio

            target_w = max(2, int(crop_w * scale_ratio) & ~1)
            target_h = max(2, int(crop_h * scale_ratio) & ~1)

            val_zone['w'] = target_w
            val_zone['h'] = target_h
            val_zone['crop_str'] = f"{crop_w}:{crop_h}:{crop_x}:{crop_y}"
            val_zone['scale_str'] = f"{target_w}:{target_h}:flags=area:threads=1"

        temp_dir = utils.create_clean_temp_dir()
        stage_timers: dict[str, float] = {"decode": 0.0, "detect": 0.0, "recognize": 0.0}

        try:
            raw_queue: queue.Queue[Any] = queue.Queue(maxsize=100)
            processed_queue: queue.Queue[Any] = queue.Queue(maxsize=100)
            start_index_queue: queue.Queue[Any] = queue.Queue()
            stop_event = threading.Event()
            error_list: list[Exception] = []
            stitched_batches: list[dict[str, Any]] = []

            def producer_thread() -> None:
                try:
                    with Capture(self.path) as v:
                        is_seeking = user_start_ms > 0

                        if is_seeking:
                            v.seek(target_start_ms)

                        current_index = 0
                        modulo = frames_to_skip + 1
                        first_queued = False

                        while not stop_event.is_set():
                            decode_start = time.perf_counter()
                            success, raw_frame, timestamp_ms = v.read()
                            stage_timers["decode"] += time.perf_counter() - decode_start

                            if not success:
                                break

                            curr_str = utils.get_srt_timestamp_from_ms(timestamp_ms - self.start_time_offset_ms).split(',')[0]

                            # Check Start Time
                            if is_seeking:
                                if timestamp_ms < target_start_ms:
                                    continue
                                else:
                                    is_seeking = False

                            # Check End Time
                            if target_end_ms is not None and timestamp_ms > target_end_ms:
                                break

                            if not first_queued:
                                start_index_queue.put(current_index)
                                first_queued = True

                            should_process_frame = (current_index % modulo == 0)
                            if should_process_frame:
                                raw_queue.put((current_index, timestamp_ms, raw_frame, curr_str))
                            else:
                                raw_queue.put((current_index, timestamp_ms, None, curr_str))

                            current_index += 1

                except Exception as e:
                    error_list.append(e)
                    stop_event.set()

                finally:
                    if not first_queued:
                        start_index_queue.put(None)
                    raw_queue.put(None)

            def worker_thread() -> None:
                graph = None
                sinks: list[Any] = []

                try:
                    while not stop_event.is_set():
                        try:
                            item = raw_queue.get(timeout=0.5)
                        except queue.Empty:
                            continue

                        if item is None:
                            raw_queue.put(None)
                            break

                        current_index, timestamp_ms, raw_frame, curr_str = item

                        if raw_frame is None:
                            processed_queue.put((current_index, timestamp_ms, None, curr_str))
                            continue

                        images_to_process: list[dict[str, Any]] = []

                        # Filter Graph
                        if graph is None:
                            graph = av.filter.Graph()
                            buffer_node = graph.add_buffer(template=raw_frame)
                            num_zones = len(self.validated_zones)

                            if num_zones == 1:
                                # Single Zone (User crop, Bottom Third, Full Frame)
                                # Pipeline: Buffer -> Crop -> Scale -> Sink
                                z = self.validated_zones[0]
                                crop_node = graph.add("crop", z['crop_str'])
                                scale_node = graph.add("scale", z['scale_str'])
                                sink_node = graph.add("buffersink")

                                buffer_node.link_to(crop_node)
                                crop_node.link_to(scale_node)
                                scale_node.link_to(sink_node)
                                sinks.append(sink_node)

                            elif num_zones == 2:
                                # Dual Zone
                                # Pipeline: Buffer -> Split -> (Crop -> Scale -> Sink) x 2
                                split_node = graph.add("split", "2")
                                buffer_node.link_to(split_node)

                                for i, z in enumerate(self.validated_zones):
                                    crop_node = graph.add("crop", z['crop_str'])
                                    scale_node = graph.add("scale", z['scale_str'])
                                    sink_node = graph.add("buffersink")

                                    split_node.link_to(crop_node, output_idx=i)
                                    crop_node.link_to(scale_node)
                                    scale_node.link_to(sink_node)
                                    sinks.append(sink_node)

                            graph.configure()

                        graph.push(raw_frame)

                        for idx, sink in enumerate(sinks):
                            processed_raw_frame = cast(av.VideoFrame, sink.pull())

                            img = utils.frame_to_array(processed_raw_frame, fmt='rgb24')
                            zone_idx = idx

                            if brightness_threshold is not None:
                                gray = (
                                    (img[..., 0].astype(np.uint16) * 77 +
                                    img[..., 1].astype(np.uint16) * 150 +
                                    img[..., 2].astype(np.uint16) * 29) >> 8
                                ).astype(np.uint8)
                                mask = gray > brightness_threshold
                                img *= mask[..., None]

                            sample = None
                            if ssim_threshold_ratio < 1:
                                w = img.shape[1]
                                if subtitle_position == "center":
                                    w_margin = int(w * 0.35)
                                    sample = img[:, w_margin:w - w_margin]
                                elif subtitle_position == "left":
                                    sample = img[:, :int(w * 0.3)]
                                elif subtitle_position == "right":
                                    sample = img[:, int(w * 0.7):]
                                elif subtitle_position == "any":
                                    sample = img
                                else:
                                    raise ValueError(f"Invalid subtitle_position: {subtitle_position}")

                            images_to_process.append({
                                'zone_idx': zone_idx,
                                'img': img,
                                'ssim_sample': sample
                            })

                        processed_queue.put((current_index, timestamp_ms, images_to_process, curr_str))

                except Exception as e:
                    error_list.append(e)
                    stop_event.set()

            # Start Threads
            producer = threading.Thread(target=producer_thread)
            producer.start()

            cpu_count = os.cpu_count() or 2
            num_workers = max(2, min(4, cpu_count))
            workers: list[threading.Thread] = []
            for _ in range(num_workers):
                t = threading.Thread(target=worker_thread)
                t.start()
                workers.append(t)

            MAX_STITCH_WIDTH = 1500
            MAX_STITCH_HEIGHT = 1500
            GRID_SPACING = 10
            FILENAME_ZERO_PADDING = 8

            batch_limits: dict[int, int] = {}
            for z_idx, z in enumerate(self.validated_zones):
                batch_limits[z_idx] = utils.get_batch_limit(z['w'], z['h'], MAX_STITCH_WIDTH, MAX_STITCH_HEIGHT, GRID_SPACING)

            def flush_batch(batch: list[Any], counter: int, zone_idx: int, prefix: str, target_map: dict[str, Any]) -> int:
                filepath, canvas_w, canvas_h, draw_instructions = utils.prepare_stitch_batch(batch, counter, zone_idx, prefix, temp_dir, target_map, MAX_STITCH_WIDTH, GRID_SPACING, FILENAME_ZERO_PADDING)
                canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
                for img, x, y in draw_instructions:
                    h, w = img.shape[:2]
                    canvas[y:y + h, x:x + w] = img
                stitched_batches.append({
                    "img": canvas,
                    "mapping": target_map[os.path.basename(filepath)],
                })
                return counter + 1

            # Consumer Logic
            det_counter = 0
            det_batches: dict[int, list[Any]] = {0: [], 1: []}

            prev_samples = [None] * len(self.validated_zones) if self.validated_zones else [None]
            expected_index = None
            success = False

            try:
                while expected_index is None and not stop_event.is_set():
                    if error_list:
                        break
                    try:
                        expected_index = start_index_queue.get(timeout=0.1)
                    except queue.Empty:
                        if not producer.is_alive():
                            break
                        continue

                if expected_index is not None:
                    buffer: dict[int, tuple[float, Any, str]] = {}
                    while not stop_event.is_set():
                        if error_list:
                            break

                        try:
                            item = processed_queue.get(timeout=0.1)
                        except queue.Empty:
                            if not producer.is_alive() and all(not w.is_alive() for w in workers) and processed_queue.empty():
                                break
                            continue

                        current_index, timestamp_ms, images_to_process, curr_str = item
                        buffer[current_index] = (timestamp_ms, images_to_process, curr_str)

                        # Process buffer sequentially
                        while expected_index in buffer:
                            timestamp_ms, images_to_process, curr_str = buffer.pop(expected_index)
                            self.frame_timestamps[expected_index] = timestamp_ms

                            if current_index % 15 == 0:
                                print(f"\rStep 1/3: Processing video... Current: {curr_str} / {target_end_str}, Frame: {expected_index + 1}", end="", flush=True)

                            if images_to_process is not None:
                                for zone_data in images_to_process:
                                    zone_idx = zone_data['zone_idx']
                                    img = zone_data['img']
                                    sample = zone_data['ssim_sample']

                                    if ssim_threshold_ratio < 1:
                                        if prev_samples[zone_idx] is not None:
                                            score = fast_ssim.ssim(prev_samples[zone_idx], sample, data_range=255)
                                            if score > ssim_threshold_ratio:
                                                prev_samples[zone_idx] = sample
                                                continue
                                        prev_samples[zone_idx] = sample

                                    det_batches[zone_idx].append({
                                        "img": img,
                                        "frame_idx": expected_index
                                    })

                                    if len(det_batches[zone_idx]) >= batch_limits[zone_idx]:
                                        det_counter = flush_batch(det_batches[zone_idx], det_counter, zone_idx, "det_stitched", stitched_batches)
                                        det_batches[zone_idx] = []

                            expected_index += 1

                    for z_idx in [0, 1]:
                        if det_batches[z_idx]:
                            det_counter = flush_batch(det_batches[z_idx], det_counter, z_idx, "det_stitched", stitched_batches)

                    if not error_list and expected_index > 0:
                        last_idx = expected_index - 1
                        final_ms = self.frame_timestamps.get(last_idx, 0)
                        final_str = utils.get_srt_timestamp_from_ms(final_ms - self.start_time_offset_ms).split(',')[0]

                        if target_end_ms is not None:
                            print(f"\rStep 1/3: Processing video... Current: {target_end_str} / {target_end_str}, Frame: {expected_index}", end="")
                            print("\nReached end time. Stopping.", flush=True)
                        else:
                            print(f"\rStep 1/3: Processing video... Current: {final_str} / {target_end_str}, Frame: {expected_index}", flush=True)

                success = True

            except KeyboardInterrupt:
                raise

            finally:
                is_aborting = not success or len(error_list) > 0

                if is_aborting:
                    stop_event.set()

                while not raw_queue.empty():
                    try:
                        raw_queue.get_nowait()
                    except queue.Empty:
                        break

                while not processed_queue.empty():
                    try:
                        processed_queue.get_nowait()
                    except queue.Empty:
                        break

                producer.join()
                for w in workers:
                    w.join()

                if error_list:
                    raise error_list[0]

            ocr_end = expected_index if expected_index is not None else 0

            if len(self.frame_timestamps) > 1:
                min_idx = min(self.frame_timestamps.keys())
                max_idx = max(self.frame_timestamps.keys())
                if max_idx > min_idx:
                    total_duration = self.frame_timestamps[max_idx] - self.frame_timestamps[min_idx]
                    self.avg_frame_duration_ms = total_duration / (max_idx - min_idx)

            if det_counter == 0:
                return

            # --------------------------------------------------------
            # Detection pass and SSIM filtering on detected text boxes
            # --------------------------------------------------------
            TIGHT_BOX_SSIM_THRESHOLD = 0.99
            total_stitched_frames = len(stitched_batches)
            print(f"Running Text-Detection-Only pass on {total_stitched_frames} filtered frame(s) stitched into {det_counter} image grid(s)...", flush=True)

            paddleocr_engine = self._create_paddleocr_engine(use_angle_cls)

            detect_start = time.perf_counter()
            parsed_detections = self._detect_stitched_batches(paddleocr_engine, stitched_batches)
            stage_timers["detect"] += time.perf_counter() - detect_start

            frames_processed = 0
            frames_deleted_count = 0
            next_print_target = 15

            empty_frames_meta: set[tuple[int, int]] = set()
            surviving_frames_meta: set[tuple[int, int]] = set()
            rec_candidates: list[dict[str, Any]] = []

            success = False

            # Process Zones
            try:
                for z_idx, zone_data in parsed_detections.items():
                    if not zone_data:
                        continue

                    groups: list[Any] = []
                    current_group: list[Any] = []
                    current_union_rects: list[list[float]] = []

                    for _, polys, frame_score, m in zone_data:
                        if not polys or len(polys) == 0:
                            frames_deleted_count += 1
                            frames_processed += 1

                            coord = (m["frame_idx"], z_idx)
                            if coord not in empty_frames_meta:
                                empty_frames_meta.add(coord)

                            if frames_processed >= next_print_target:
                                print(f"\rAnalyzing frame {frames_processed} of {total_stitched_frames}", end="", flush=True)
                                next_print_target = frames_processed + 15

                            continue

                        line_rects = utils.get_line_rects(polys)

                        if not current_group:
                            current_group = [(m["frame_idx"], line_rects, frame_score, m)]
                            current_union_rects = line_rects
                        else:
                            if utils.are_rect_lists_similar(current_union_rects, line_rects, tolerance=0.05):
                                current_group.append((m["frame_idx"], line_rects, frame_score, m))
                                new_unions: list[list[float]] = []
                                for u_rect, l_rect in zip(current_union_rects, line_rects):
                                    new_unions.append([
                                        min(u_rect[0], l_rect[0]), min(u_rect[1], l_rect[1]),
                                        max(u_rect[2], l_rect[2]), max(u_rect[3], l_rect[3])
                                    ])
                                current_union_rects = new_unions
                            else:
                                groups.append((current_union_rects, current_group))
                                current_group = [(m["frame_idx"], line_rects, frame_score, m)]
                                current_union_rects = line_rects

                    if current_group:
                        groups.append((current_union_rects, current_group))

                    # SSIM & Repacking
                    MAX_GRIDS_PER_CHUNK = 30

                    chunks: list[tuple[list[Any], set[str]]] = []
                    current_chunk_groups: list[Any] = []
                    current_chunk_grids: set[str] = set()

                    for union_rects, group_frames in groups:
                        group_grids = set()
                        for _, _, _, m in group_frames:
                            group_grids.add(m["grid_file"])

                        if len(current_chunk_grids | group_grids) > MAX_GRIDS_PER_CHUNK and current_chunk_groups:
                            chunks.append((current_chunk_groups, current_chunk_grids))
                            current_chunk_groups = []
                            current_chunk_grids = set()

                        current_chunk_groups.append((union_rects, group_frames))
                        current_chunk_grids.update(group_grids)

                    if current_chunk_groups:
                        chunks.append((current_chunk_groups, current_chunk_grids))

                    for chunk_groups, chunk_grids in chunks:
                        loaded_grids: dict[str, Any] = {}

                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            for g_file, img_array in executor.map(utils.load_grid, chunk_grids):
                                loaded_grids[g_file] = img_array

                        group_args = [
                            (union_rects, group_frames, loaded_grids, TIGHT_BOX_SSIM_THRESHOLD)
                            for union_rects, group_frames in chunk_groups
                        ]

                        for ssim_args in group_args:
                            surviving_items, local_deleted = utils.process_ssim_group(*ssim_args)
                            frames_deleted_count += local_deleted

                            for item in surviving_items:
                                surviving_frames_meta.add((item["frame_idx"], z_idx))
                                rec_candidates.append({
                                    "frame_idx": item["frame_idx"],
                                    "zone_idx": z_idx,
                                    "img": item["img"],
                                })

                            frames_processed += len(ssim_args[1])

                            if frames_processed >= next_print_target:
                                print(f"\rAnalyzing frame {frames_processed} of {total_stitched_frames}", end="", flush=True)
                                next_print_target = frames_processed + 15

                        loaded_grids.clear()

                print(f"\rAnalyzing frame {frames_processed} of {total_stitched_frames}", end="", flush=True)
                success = True

            except KeyboardInterrupt:
                raise

            finally:
                is_aborting = not success or len(error_list) > 0

                if is_aborting:
                    stop_event.set()

                if error_list:
                    raise error_list[0]

            print(f"\nFiltered out {frames_deleted_count} redundant frame(s) via Text-Detection and tight-box SSIM analysis.", flush=True)

            rec_counter = len(rec_candidates)

            if rec_counter == 0:
                return

            # --------------------------------------------------------
            # Recognition Pass
            # --------------------------------------------------------
            recognize_start = time.perf_counter()
            print("Starting PaddleOCR (in-memory)...", flush=True)
            ocr_outputs = self._recognize_candidates_in_memory(paddleocr_engine, rec_candidates, use_angle_cls)
            print()
            stage_timers["recognize"] += time.perf_counter() - recognize_start

            active_frame_coords = surviving_frames_meta | empty_frames_meta

            frame_predictions_dict: dict[int, dict[int, PredictedFrames]] = {0: {}, 1: {}}

            for frame_index, zone_index in active_frame_coords:
                ocr_result = ocr_outputs.get((frame_index, zone_index), [])
                pred_data = [ocr_result] if ocr_result else [[]]

                predicted_frame = PredictedFrames(frame_index, pred_data, conf_threshold_ratio, zone_index, lang, normalize_to_simplified_chinese)
                frame_predictions_dict[zone_index][frame_index] = predicted_frame

            frame_predictions_list: dict[int, list[PredictedFrames]] = {}

            for zone_idx in frame_predictions_dict:
                frames = sorted(frame_predictions_dict[zone_idx].values(), key=lambda f: f.start_index)

                if not frames:
                    continue

                for i in range(len(frames) - 1):
                    current_pred = frames[i]
                    next_pred = frames[i + 1]

                    current_pred.end_index = next_pred.start_index - 1

                if frames:
                    frames[-1].end_index = ocr_end - 1

                frame_predictions_list[zone_idx] = frames

            self.pred_frames_zone1 = frame_predictions_list.get(0, [])
            self.pred_frames_zone2 = frame_predictions_list.get(1, [])

            print(
                "Stage timings: "
                f"decode={stage_timers['decode']:.2f}s, "
                f"detect={stage_timers['detect']:.2f}s, "
                f"recognize={stage_timers['recognize']:.2f}s",
                flush=True
            )

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def get_subtitles(self, sim_threshold: int, max_merge_gap_sec: float, lang: str, post_processing: bool, min_subtitle_duration_sec: float, subtitle_alignments: list[str | None]) -> str:
        self._generate_subtitles(sim_threshold, max_merge_gap_sec, lang, post_processing, min_subtitle_duration_sec, subtitle_alignments)

        srt_lines: list[str] = []
        for i, sub in enumerate(self.pred_subs, 1):
            start_time, end_time = self._get_srt_timestamps(sub)

            text = sub.text
            tag = subtitle_alignments[sub.zone_index]
            if tag:
                text = f"{{\\{tag}}}{sub.text}"

            srt_lines.append(f'{i}\n{start_time} --> {end_time}\n{text}\n\n')

        return ''.join(srt_lines)

    def _generate_subtitles(self, sim_threshold: int, max_merge_gap_sec: float, lang: str, post_processing: bool, min_subtitle_duration_sec: float, subtitle_alignments: list[str | None]) -> None:
        print("Generating subtitles...", flush=True)

        subs_zone1 = self._process_single_zone(self.pred_frames_zone1, sim_threshold, max_merge_gap_sec, lang, post_processing, min_subtitle_duration_sec)
        subs_zone2 = self._process_single_zone(self.pred_frames_zone2, sim_threshold, max_merge_gap_sec, lang, post_processing, min_subtitle_duration_sec)

        if subs_zone1 and not subs_zone2:
            self.pred_subs = subs_zone1
        elif not subs_zone1 and subs_zone2:
            self.pred_subs = subs_zone2
        elif subs_zone1 and subs_zone2:
            if subtitle_alignments[0] != subtitle_alignments[1]:
                self.pred_subs = sorted(subs_zone1 + subs_zone2, key=lambda s: s.index_start)
            else:
                self.pred_subs = self._merge_dual_zone_subtitles(subs_zone1, subs_zone2)
        else:
            self.pred_subs = []

    def _process_single_zone(self, pred_frames: list[PredictedFrames], sim_threshold: int, max_merge_gap_sec: float, lang: str,
                             post_processing: bool, min_subtitle_duration_sec: float) -> list[PredictedSubtitle]:
        if not pred_frames:
            return []

        language_mapping = {
            "en": "en",
            "fr": "fr",
            "german": "de",
            "it": "it",
            "es": "es",
            "pt": "pt"
        }

        language_model = None
        if post_processing:
            if lang in language_mapping:
                language_model = wordninja.LanguageModel(language=language_mapping[lang])

        subs: list[PredictedSubtitle] = []
        for frame in sorted(pred_frames, key=lambda f: f.start_index):
            new_sub = PredictedSubtitle([frame], frame.zone_index, sim_threshold, lang, language_model)
            if not new_sub.text:
                continue

            if subs:
                last_sub = subs[-1]
                if self._is_gap_mergeable(last_sub, new_sub, max_merge_gap_sec) and last_sub.is_similar_to(new_sub):
                    last_sub.frames.extend(new_sub.frames)
                    last_sub.frames.sort(key=lambda f: f.start_index)
                else:
                    subs.append(new_sub)
            else:
                subs.append(new_sub)

        for sub in subs:
            sub.finalize_text(post_processing)

        # Filter out subs that are too short
        filtered_subs = [
            sub for sub in subs if self._get_subtitle_duration_sec(sub) >= min_subtitle_duration_sec
        ]

        if not filtered_subs:
            return []

        # Re-merge the cleaned-up list of subtitles if applicable
        cleaned_subs = [filtered_subs[0]]
        for next_sub in filtered_subs[1:]:
            last_sub = cleaned_subs[-1]
            if self._is_gap_mergeable(last_sub, next_sub, max_merge_gap_sec) and last_sub.is_similar_to(next_sub):
                last_sub.frames.extend(next_sub.frames)
                last_sub.frames.sort(key=lambda f: f.start_index)
                last_sub.finalize_text(post_processing)
            else:
                cleaned_subs.append(next_sub)

        return cleaned_subs

    def _merge_dual_zone_subtitles(self, subs1: list[PredictedSubtitle], subs2: list[PredictedSubtitle]) -> list[PredictedSubtitle]:
        all_subs = sorted(subs1 + subs2, key=lambda s: s.index_start)

        if not all_subs:
            return []

        merged_subs = [all_subs[0]]
        for current_sub in all_subs[1:]:
            last_sub = merged_subs[-1]

            if current_sub.index_start <= last_sub.index_end:
                last_zone_info = self.validated_zones[last_sub.zone_index]
                current_zone_info = self.validated_zones[current_sub.zone_index]

                if current_zone_info['midpoint_y'] < last_zone_info['midpoint_y']:
                    last_sub.text = f"{current_sub.text}\n{last_sub.text}"
                else:
                    last_sub.text = f"{last_sub.text}\n{current_sub.text}"

                last_sub.frames.extend(current_sub.frames)
                last_sub.frames.sort(key=lambda f: f.start_index)
            else:
                merged_subs.append(current_sub)

        return merged_subs

    def _get_srt_timestamps(self, sub: PredictedSubtitle) -> tuple[str, str]:
        start_ms, end_ms = self._get_subtitle_ms_times(sub)
        start_time = utils.get_srt_timestamp_from_ms(start_ms)
        end_time = utils.get_srt_timestamp_from_ms(end_ms)
        return start_time, end_time

    def _get_subtitle_ms_times(self, sub: PredictedSubtitle) -> tuple[float, float]:
        start_time_ms = self.frame_timestamps.get(sub.index_start, 0)
        end_time_ms = self.frame_timestamps.get(sub.index_end + 1)

        # For the end time, we try to get the timestamp of the next frame, if it doesn't exist, we fall back to estimating duration of last frame
        if end_time_ms is None:
            last_frame_ms = self.frame_timestamps.get(sub.index_end, start_time_ms)
            end_time_ms = last_frame_ms + self.avg_frame_duration_ms

        # Apply the correction to align with the container's start time
        corrected_start_time_ms = start_time_ms - self.start_time_offset_ms
        corrected_end_time_ms = end_time_ms - self.start_time_offset_ms

        return corrected_start_time_ms, corrected_end_time_ms

    def _get_subtitle_duration_sec(self, sub: PredictedSubtitle) -> float:
        start_ms, end_ms = self._get_subtitle_ms_times(sub)
        return (end_ms - start_ms) / 1000

    def _is_gap_mergeable(self, last_sub: PredictedSubtitle, next_sub: PredictedSubtitle, max_merge_gap_sec: float) -> bool:
        _, last_end_ms = self._get_subtitle_ms_times(last_sub)
        next_start_ms, _ = self._get_subtitle_ms_times(next_sub)
        gap_ms = next_start_ms - last_end_ms
        return gap_ms <= (max_merge_gap_sec * 1000)

    def _create_paddleocr_engine(self, use_angle_cls: bool) -> Any:
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except Exception as e:
            raise SystemExit(
                "Unsupported Hardware Error: PaddleOCR is not installed. Install paddleocr and paddlepaddle-gpu in Colab."
            ) from e

        init_kwargs: dict[str, Any] = {
            "use_gpu": True,
            "lang": self.lang,
            "show_log": False,
            "use_angle_cls": use_angle_cls,
            "det_model_dir": self.det_model_dir,
            "rec_model_dir": self.rec_model_dir,
            "cls_model_dir": self.cls_model_dir,
        }

        return PaddleOCR(**init_kwargs)

    def _detect_stitched_batches(self, ocr: Any, stitched_batches: list[dict[str, Any]]) -> dict[int, list[Any]]:
        parsed_detections: dict[int, list[Any]] = {0: [], 1: []}
        total = len(stitched_batches)

        for idx, batch in enumerate(stitched_batches, 1):
            result = ocr.ocr(batch["img"], det=True, rec=False, cls=False)
            det_polys = self._normalize_detection_result(result)
            mapping = batch["mapping"]
            zone_idx = mapping[0]["zone_idx"]

            temp_polys_dict: dict[int, list[Any]] = {m["frame_idx"]: [] for m in mapping}

            for poly, score in det_polys:
                for adjusted_poly, m in utils.unstitch_polygon(poly, mapping):
                    temp_polys_dict[m["frame_idx"]].append({"poly": adjusted_poly, "score": score})

            for m in mapping:
                polys_data = temp_polys_dict[m["frame_idx"]]
                frame_score = sum(p["score"] for p in polys_data) / len(polys_data) if polys_data else 0.0
                extracted_polygons = [p["poly"] for p in polys_data]
                parsed_detections[zone_idx].append((m["frame_idx"], extracted_polygons, frame_score, m))

            print(f"\rStep 2/3: Performing Text-Detection on image {idx} of {total}", end="", flush=True)

        print()
        for z_idx in parsed_detections:
            parsed_detections[z_idx].sort(key=lambda x: x[0])
        return parsed_detections

    def _recognize_candidates_in_memory(self, ocr: Any, rec_candidates: list[dict[str, Any]], use_angle_cls: bool) -> dict[tuple[int, int], list[Any]]:
        ocr_outputs: dict[tuple[int, int], list[Any]] = {}
        total = len(rec_candidates)

        for idx, candidate in enumerate(rec_candidates, 1):
            result = ocr.ocr(candidate["img"], det=True, rec=True, cls=use_angle_cls)
            normalized = self._normalize_paddleocr_result(result)
            coord_key = (candidate["frame_idx"], candidate["zone_idx"])
            ocr_outputs[coord_key] = normalized
            print(f"\rStep 3/3: Performing OCR on image {idx} of {total}", end="", flush=True)

        return ocr_outputs

    def _normalize_detection_result(self, result: Any) -> list[tuple[list[list[float]], float]]:
        normalized: list[tuple[list[list[float]], float]] = []
        if not result:
            return normalized

        output = result[0] if isinstance(result, list) and len(result) == 1 and isinstance(result[0], list) else result

        for item in output:
            if not item:
                continue

            if isinstance(item, (list, tuple)) and len(item) >= 2:
                box = item[0]
                score = item[1]

                if isinstance(box, (list, tuple)) and isinstance(score, (int, float)):
                    normalized.append(([[float(pt[0]), float(pt[1])] for pt in box], float(score)))

        return normalized

    def _normalize_paddleocr_result(self, result: Any) -> list[Any]:
        normalized: list[Any] = []
        if not result:
            return normalized

        output = result[0] if isinstance(result, list) and len(result) == 1 and isinstance(result[0], list) else result

        for item in output:
            if not item:
                continue

            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[0], (list, tuple)):
                box = item[0]
                text_info = item[1]
                if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                    text = str(text_info[0])
                    score = float(text_info[1])
                    normalized.append([[[float(pt[0]), float(pt[1])] for pt in box], (text, score)])

        return normalized
