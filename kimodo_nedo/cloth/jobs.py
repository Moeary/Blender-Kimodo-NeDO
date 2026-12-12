"""Run one external NeDO worker and bake its output into the active Blender scene."""

import json
import os
import zipfile
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import uuid

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import colliders, fit_validation, geometry
from .. import services


_active_job = None
POSE_TIMER_INTERVAL = 0.04
WORKER_TIMER_INTERVAL = 0.12


def _dense_frame_rows(settings, start, end):
    ranges = [(settings.local_substeps_start, settings.local_substeps_end)]
    extra_ranges = settings.local_substeps_extra_ranges.strip()
    if extra_ranges:
        for token in re.split(r"[,，]", extra_ranges):
            match = re.fullmatch(r"\s*(-?[0-9]+)\s*-\s*(-?[0-9]+)\s*", token)
            if match is None:
                raise ValueError("其他加密帧段须填写起始帧-结束帧，并用逗号分隔")
            ranges.append(tuple(int(value) for value in match.groups()))
    frames = set()
    for first, last in ranges:
        if first > last:
            raise ValueError("加密子步的结束帧须不早于起始帧")
        frames.update(range(max(start + 1, first), min(end, last) + 1))
    return {frame: row for row, frame in enumerate(sorted(frames))}


def active_job():
    return _active_job


def start_job(context, kind):
    global _active_job
    if _active_job is not None:
        raise ValueError("已有 NeDO 任务在运行")
    job = WorkerJob(context, kind)
    _active_job = job
    return job


def stop_active_job():
    job = active_job()
    if job is not None:
        job.close()


@persistent
def cancel_on_load(*_args):
    stop_active_job()


class WorkerJob:
    def __init__(self, context, kind):
        self.scene = context.scene
        self.view_layer = context.view_layer
        self.settings = self.scene.kn_cloth
        self.kind = kind
        self.backend_label = "NeDO API"
        self.connection = None if kind == "export" else services.connection(context, "nedo")
        self.proc = None
        self.log_path = None
        self.tmp = None
        self.timer = None
        self.manager = context.window_manager
        self.window = context.window
        self.body = None
        self.body_subframes = None
        self.pin_subframes = None
        self.tack_subframes = None
        self.dense_rows = {}
        self.dense_body_subframes = None
        self.dense_pin_subframes = None
        self.dense_tack_subframes = None
        self.pin_armature = None
        self.pin_start = None
        self.pin_frames = None
        self.skin_guides = None
        self.guard_skin = False
        self.surface_tacks = None
        self.temporary_tacks = None
        self.tack_frames = None
        self.restore_frame = None
        self.cancel_requested = False
        self.finished = False
        self.phase = "prepare"
        self.progress = 0.0
        self.message = "准备导出 NeDO 输入" if kind == "export" else "准备运行 NeDO"

    def set_poll_interval(self, interval):
        previous_timer = self.timer
        self.timer = self.manager.event_timer_add(interval, window=self.window)
        if previous_timer is not None:
            self.manager.event_timer_remove(previous_timer)

    def prepare(self, context):
        self.tmp = tempfile.TemporaryDirectory(prefix="nedo_cloth_")
        self.tmp_path = Path(self.tmp.name)
        if self.kind == "check":
            self.log_path = self.tmp_path / "check.log"
            self.launch("check")
            self.message = f"正在检测 {self.backend_label} 运行环境"
            return

        settings = self.settings
        self.half_frame_cache = settings.half_frame_cache
        self.garment = settings.active_garment
        self.collider = settings.collider
        if not geometry.is_garment(self.garment):
            raise ValueError("请先导入或选择 NeDO 衣物")
        if any(obj.name not in self.view_layer.objects for obj in self.garment.objects
               if geometry.is_panel(obj, self.garment)):
            raise ValueError("NeDO 衣片需要位于当前视图层")
        if self.collider is None and not settings.without_collider:
            raise ValueError("请选择一个身体碰撞网格")
        if settings.without_collider:
            self.collider = None

        self.fit_panels = None
        if self.kind == "fit":
            if self.collider is None:
                raise ValueError("局部试穿需要身体碰撞网格")
            self.fit_panels = sorted(obj[geometry.PANEL_INDEX] for obj in context.selected_objects
                                     if geometry.is_panel(obj, self.garment))
            if not self.fit_panels:
                raise ValueError("请选择需要活动的衣片")
            if self.scene.frame_subframe:
                raise ValueError("请把角色停在一个整数摆衣帧")
            self.start = self.scene.frame_current
            self.end = self.start + settings.fit_preview_frames - 1
            self.half_frame_cache = False
        else:
            self.start = self.scene.frame_start if settings.use_scene_range else settings.frame_start
            self.end = self.scene.frame_end if settings.use_scene_range else settings.frame_end
        self.frame_count = self.end - self.start + 1
        if self.frame_count < 2:
            raise ValueError("模拟帧段至少需要两帧")
        self.fps = self.scene.render.fps / self.scene.render.fps_base
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("场景帧率须为正数")
        self.unit = geometry.scene_scale(self.scene)
        self.collider_sampler = None
        if self.collider is not None:
            self.collider_sampler = colliders.ColliderSampler(settings, self.view_layer, self.unit)
        raw_folder = settings.cache_directory.strip()
        self.relative_cache = raw_folder.startswith("//")
        if self.relative_cache and not bpy.data.filepath:
            raise ValueError("请先保存 .blend，或填写绝对缓存目录")
        folder = Path(bpy.path.abspath(raw_folder)).expanduser()
        if not raw_folder or not folder.is_absolute():
            raise ValueError("请填写绝对缓存目录或相对于 .blend 的 // 路径")
        folder.mkdir(parents=True, exist_ok=True)
        run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        prefix = "nedo_fit" if self.fit_panels is not None else "nedo"
        self.cache_path = folder / f"{prefix}_{run_id}.mdd"
        self.log_path = self.cache_path.with_suffix(".log")
        self.input_path = self.tmp_path / "input.npz"
        self.output_path = self.tmp_path / "output.npz"
        self.solve_params = {
            "fps": np.float32(self.fps),
            "substeps": np.int32(settings.substeps),
            "iterations": np.int32(settings.iterations),
            "fit_contacts": np.bool_(settings.fit_contacts),
            "mesh_contacts": np.bool_(settings.mesh_contacts and not settings.without_collider),
            "winding_body_contacts": np.bool_(settings.winding_body_contacts and self.collider is not None),
            "local_clearance_m": np.float32(settings.local_clearance_mm * 0.001),
        }
        if (self.garment.get("nedo_limit_mm") and self.garment.get("nedo_tight_contacts")
                and self.collider is not None):
            self.solve_params.update(fit_contacts=np.bool_(True), mesh_contacts=np.bool_(True),
                                     winding_body_contacts=np.bool_(True),
                                     body_contact_radius=np.float32(.0015), cloth_contact_radius=np.float32(.00055))
        if settings.custom_fabric:
            for parameter in ("density", "tri_ke", "tri_ka", "edge_ke", "friction", "stitch_stiffness"):
                self.solve_params[parameter] = np.float32(getattr(settings, parameter))
        if settings.separate_cloth_friction:
            self.solve_params["cloth_friction"] = np.float32(settings.cloth_friction)
        if self.solve_params["winding_body_contacts"]:
            self.solve_params["body_motion_margin_m"] = np.float32(settings.body_motion_margin_mm * 0.001)
        if settings.custom_contact_radii:
            self.solve_params["body_contact_radius"] = np.float32(settings.body_contact_mm * 0.001)
            self.solve_params["cloth_contact_radius"] = np.float32(settings.cloth_contact_mm * 0.001)
        if settings.custom_damping:
            self.solve_params["damping_rate"] = np.float32(settings.damping_rate)

        self.restore_frame = self.scene.frame_current, self.scene.frame_subframe
        self.scene.frame_set(self.start)
        self.snapshot = geometry.snapshot_cloth(self.garment, self.unit)
        if self.fit_panels is not None:
            offsets = self.snapshot.panel_offsets
            inactive = [np.arange(begin, end, dtype=np.int32)
                        for index, (begin, end) in enumerate(zip(offsets, offsets[1:]))
                        if index not in self.fit_panels]
            if inactive:
                frozen = np.concatenate(inactive)
                arrays = self.snapshot.arrays
                arrays["pin_indices"] = np.union1d(arrays["pin_indices"], frozen)
                self.snapshot.tack_indices = np.setdiff1d(self.snapshot.tack_indices, frozen)
            self.snapshot.arrays.pop("protected_pin_indices", None)
        if self.fit_panels is None and geometry.BOUNDED_CONTACT_REGIONS in self.garment:
            bounded = geometry.bounded_contact_inputs(self.garment, self.snapshot, self.start, self.end)
            if bounded and not self.solve_params["winding_body_contacts"]:
                raise ValueError("受限遮挡接触需要真实人体 Mesh 和绕数人体接触")
            self.solve_params.update(bounded)
        if self.fit_panels is None and settings.winding_body_contacts and settings.body_guided_contacts and not settings.without_collider:
            first, last = settings.body_guide_start, settings.body_guide_end
            if first > last:
                raise ValueError("同侧接触的结束帧须不早于起始帧")
            first, last = max(self.start + 1, first), min(self.end, last)
            if first <= last:
                if not self.solve_params["winding_body_contacts"]:
                    raise ValueError("同侧接触方向需要真实人体 Mesh")
                self.solve_params.update(
                    contact_guide_vectors=geometry.contact_guide_vectors(self.garment, self.snapshot),
                    contact_guide_frames=np.array([first - self.start, last - self.start], dtype=np.int32),
                    contact_guide_extra_m=np.float32(settings.body_guide_extra_mm * .001),
                )
        if self.fit_panels is None and settings.sewing_bend:
            begin, end = settings.sewing_bend_start, settings.sewing_bend_end
            if begin > end:
                raise ValueError("缝线弯折的结束帧须不早于起始帧")
            frames = np.arange(self.start, self.end + 1)
            gain = (np.minimum(frames - begin + 1, end - frames + 1) / 6).clip(0, 1)
            if gain[1:].any():
                hinges, angles, lengths = geometry.sewing_hinges(self.garment, self.snapshot, settings.sewing_bend_groups)
                self.solve_params.update(sewing_hinges=hinges, sewing_angles=angles,
                                         sewing_weights=lengths * np.float32(settings.sewing_bend_coefficient),
                                         sewing_gain=gain.astype(np.float32))
        if settings.limit_extra_updates:
            weights = self.snapshot.extra_update_weights
            if not np.any(weights):
                raise ValueError(f"请给衣片的 {geometry.EXTRA_UPDATE_GROUP} 顶点组分配权重")
            self.solve_params["extra_update_weights"] = weights
            self.solve_params["extra_update_base"] = np.int32(settings.extra_update_base)
        if settings.body_exposed_contacts and self.solve_params["winding_body_contacts"]:
            exposed = self.snapshot.exposed_contact_indices
            if not len(exposed):
                raise ValueError(f"请给衣片的 {geometry.EXPOSED_CONTACT_GROUP} 顶点组分配权重大于 0.5 的顶点")
            self.solve_params["exposed_contact_indices"] = exposed
        if self.collider is not None and settings.weighted_local_clearance:
            self.solve_params["clearance_weights"] = self.snapshot.clearance_weights
        if settings.body_motion_group_only and self.solve_params.get("body_motion_margin_m", 0) > 0:
            motion_contact = self.snapshot.motion_contact_indices
            if not len(motion_contact):
                raise ValueError(f"请给衣片的 {geometry.MOTION_CONTACT_GROUP} 顶点组分配权重大于 0.5 的顶点")
            self.solve_params["motion_contact_indices"] = motion_contact
        if settings.use_panel_fabrics or self.snapshot.panel_fabrics is not None:
            self.solve_params.update(geometry.fabric_overrides(self.snapshot, include_materials=settings.use_panel_fabrics))
        if settings.use_panel_fabrics:
            self.solve_params.update(geometry.directional_bend_inputs(self.garment, self.snapshot))
        if settings.use_weighted_fabric:
            weights = self.snapshot.fabric_blend_weights
            if not np.any(weights):
                raise ValueError(f"请给 {geometry.FABRIC_BLEND_GROUP} 顶点组分配权重")
            density, bending = geometry.fabric_coefficients(settings.weighted_fabric)
            if density < 0 and bending < 0:
                raise ValueError("请选择包含面密度或弯曲刚度的局部目标面料")
            self.solve_params["fabric_blend"] = weights[self.snapshot.arrays["faces"]].mean(axis=1)
            if density >= 0:
                self.solve_params["blend_density"] = np.float32(density)
            if bending >= 0:
                self.solve_params["blend_edge_ke"] = np.float32(bending)
        self.validate_initial_fit = settings.validate_initial_fit and self.fit_panels is None
        if self.validate_initial_fit:
            pairs = fit_validation.count_crossings(self.snapshot.arrays["positions"], self.snapshot.arrays["faces"])
            if pairs:
                raise ValueError(f"第 {self.start} 帧衣片自相交 {pairs} 对，请在摆位阶段分开布层")
        pin_indices = self.snapshot.arrays["pin_indices"]
        if settings.tack_enabled and len(self.snapshot.tack_indices):
            tack_indices = self.snapshot.tack_indices
            if self.collider is None:
                raise ValueError("人体假缝需要身体碰撞网格")
            if np.intersect1d(tack_indices, pin_indices).size:
                raise ValueError("同一个衣片顶点不能同时属于 NeDO Pin 和 NeDO Tack")
            weights = np.ones(self.frame_count, dtype=np.float32)
            if self.fit_panels is None and settings.tack_release:
                frame_numbers = np.arange(self.start, self.end + 1, dtype=np.int32)
                remaining = settings.tack_release_frame - frame_numbers
                if settings.tack_fade_frames:
                    t = np.clip(remaining / settings.tack_fade_frames, 0, 1)
                    weights[:] = t * t * (3 - 2 * t)
                else:
                    weights[:] = remaining > 0
            if weights.any():
                self.tack_positions = self.snapshot.arrays["positions"][tack_indices]
                self.tack_frames = np.empty((self.frame_count, len(tack_indices), 3), dtype=np.float32)
                self.solve_params["tack_indices"] = tack_indices
                self.solve_params["tack_strengths"] = weights * np.float32(settings.tack_stiffness)
        if self.fit_panels is not None:
            self.iteration_samples = self.edge_contact_samples = None
            self.body_subframes = self.pin_subframes = self.tack_subframes = None
            sample, primary = self.collider_sampler.sample(context.evaluated_depsgraph_get())
            self.body = np.broadcast_to(sample, (self.frame_count, *sample.shape))
            self.body_faces = self.collider_sampler.faces
            if self.tack_frames is not None:
                self.tack_frames[:] = geometry.SurfaceTacks.bind(
                    self.tack_positions, primary, self.collider_sampler.primary_faces,
                ).evaluate(primary)
            self.finish_sampling()
            return
        self.skin_limit = float(self.garment.get("nedo_limit_mm", 0.)) * .001
        if self.skin_limit > 0:
            self.skin_source = self.garment.get("nedo_mesh_source")
            if self.skin_source is None or self.skin_source.name not in self.view_layer.objects:
                raise ValueError("贴身模式需要原衣网格位于当前视图层，请恢复原物体或将蒙皮限位设为 0")
            self.skin_ids = np.asarray(self.garment["nedo_source_indices"], dtype=np.int32)
            self.skin_topology = tuple(json.loads(self.garment["nedo_source_topology"]))
            if (len(self.skin_ids) != len(self.snapshot.arrays["positions"]) or np.any(self.skin_ids < 0)
                    or np.any(self.skin_ids >= self.skin_topology[0])):
                raise ValueError("原衣顶点映射失效，请重新转换")
            self.skin_guides = np.lib.format.open_memmap(
                self.tmp_path / "skin.npy", "w+", dtype=np.float32,
                shape=(self.frame_count, len(self.skin_ids), 3))
            self.skin_pins = pin_indices
            self.guard_skin = bool(self.collider and self.garment.get("nedo_guard_skin"))
        self.pin_bone = settings.pin_anchor_bone
        self.pin_surface = settings.pin_surface and self.collider is not None
        if len(pin_indices) and (self.skin_guides is not None or self.pin_bone or self.pin_surface):
            if self.skin_guides is None and not self.pin_surface:
                self.pin_armature = self.collider.find_armature() if self.collider else None
                if self.pin_armature is None or self.pin_bone not in self.pin_armature.pose.bones:
                    raise ValueError("固定点跟随骨骼须来自身体网格的骨架")
            self.pin_positions = self.snapshot.arrays["positions"][pin_indices]
            self.pin_frames = np.empty((self.frame_count, len(pin_indices), 3), dtype=np.float32)
        if "protected_pin_indices" in self.snapshot.arrays and self.pin_frames is None:
            raise ValueError(f"{geometry.ANCHOR_CLEARANCE_GROUP} 需要固定点随身体表面或骨骼")
        self.iteration_samples = np.empty(self.frame_count, dtype=np.int32) if settings.keyframed_iterations else None
        self.edge_contact_samples = (np.zeros(self.frame_count, dtype=np.bool_)
                                     if self.solve_params["winding_body_contacts"] else None)
        self.next_frame = self.start
        segments = min(settings.body_sample_segments, settings.substeps)
        self.subframe_steps = tuple(round(settings.substeps * i / segments) for i in range(1, segments))
        if settings.local_substeps:
            self.dense_rows = _dense_frame_rows(settings, self.start, self.end)
            if self.dense_rows:
                if self.collider is None:
                    raise ValueError("真实蒙皮加密采样需要身体碰撞网格")
                self.dense_steps = tuple(range(1, 2 * settings.substeps))
                self.shared_steps = {2 * step - 1: i for i, step in enumerate(self.subframe_steps)}
        self.next_subframe = 0
        self.phase = "sample"
        if self.collider is None:
            self.body = np.empty((self.frame_count, 0, 3), dtype=np.float32)
            self.body_faces = np.empty((0, 3), dtype=np.int32)
            self.subframe_steps = ()
            if self.iteration_samples is None and self.skin_guides is None:
                self.finish_sampling()

    def sample(self, context):
        deadline = time.monotonic() + 0.05
        while True:
            frame = self.next_frame
            dense_row = self.dense_rows.get(frame)
            dense = dense_row is not None
            steps = self.dense_steps if dense else self.subframe_steps
            intermediate = frame > self.start and self.next_subframe < len(steps)
            frame_number = frame - 1 if intermediate else frame
            subframe = 0
            if intermediate:
                denominator = int(self.solve_params["substeps"]) * (2 if dense else 1)
                subframe = steps[self.next_subframe] / denominator
                pose_index = (dense_row if dense else frame - self.start - 1), self.next_subframe
                pin_samples = self.dense_pin_subframes if dense else self.pin_subframes
                tack_samples = self.dense_tack_subframes if dense else self.tack_subframes
            else:
                pose_index = frame - self.start
                pin_samples, tack_samples = self.pin_frames, self.tack_frames
            self.scene.frame_set(frame_number, subframe=subframe)
            if self.skin_guides is not None:
                with context.temp_override(scene=self.scene, view_layer=self.view_layer):
                    source, _, _ = geometry.collider_sample(
                        self.skin_source, bpy.context.evaluated_depsgraph_get(), self.unit, self.skin_topology,
                    )
                guide = source[self.skin_ids]
                if frame == self.start:
                    self.skin_offset = self.snapshot.arrays["positions"] - guide
                guide += self.skin_offset
                if not intermediate:
                    self.skin_guides[pose_index] = guide
                if pin_samples is not None:
                    pin_samples[pose_index] = guide[self.skin_pins]
            if not intermediate:
                if self.iteration_samples is not None:
                    self.iteration_samples[pose_index] = self.settings.iterations
                if self.edge_contact_samples is not None:
                    self.edge_contact_samples[pose_index] = self.settings.edge_skin_contacts
            if self.collider_sampler is not None:
                try:
                    with context.temp_override(scene=self.scene, view_layer=self.view_layer):
                        depsgraph = bpy.context.evaluated_depsgraph_get()
                        sample, primary = self.collider_sampler.sample(depsgraph)
                        if self.validate_initial_fit and frame == self.start:
                            pairs = fit_validation.count_crossings(
                                self.snapshot.arrays["positions"], self.snapshot.arrays["faces"],
                                sample, self.collider_sampler.faces,
                            )
                            if pairs:
                                raise ValueError(f"起始衣片与人体网格相交 {pairs} 对，请先检查试穿")
                        if tack_samples is not None:
                            if self.temporary_tacks is None:
                                self.temporary_tacks = geometry.SurfaceTacks.bind(
                                    self.tack_positions, primary, self.collider_sampler.primary_faces,
                                )
                            tack_samples[pose_index] = self.temporary_tacks.evaluate(primary)
                        if self.skin_guides is None and self.pin_surface and pin_samples is not None:
                            if self.surface_tacks is None:
                                self.surface_tacks = geometry.SurfaceTacks.bind(
                                    self.pin_positions, primary, self.collider_sampler.primary_faces,
                                )
                            pin_samples[pose_index] = self.surface_tacks.evaluate(primary)
                        elif self.pin_armature is not None:
                            pose = self.pin_armature.evaluated_get(depsgraph)
                            matrix = np.array(
                                pose.matrix_world @ pose.pose.bones[self.pin_bone].matrix,
                                dtype=np.float64,
                            )
                            matrix[:3, 3] *= self.unit
                            if self.pin_start is None:
                                self.pin_start = np.linalg.inv(matrix)
                            transform = matrix @ self.pin_start
                            pin_samples[pose_index] = (
                                self.pin_positions @ transform[:3, :3].T + transform[:3, 3]
                            )
                except (ValueError, RuntimeError) as error:
                    raise ValueError(f"碰撞体采样第 {frame_number + subframe:g} 帧失败 · {error}") from error
            if self.body is None:
                self.body_faces = self.collider_sampler.faces
                self.body = np.lib.format.open_memmap(
                    self.tmp_path / "body.npy", "w+", dtype=np.float32,
                    shape=(self.frame_count, len(sample), 3))
                if self.subframe_steps:
                    prefix = self.frame_count - 1, len(self.subframe_steps)
                    self.body_subframes = np.lib.format.open_memmap(
                        self.tmp_path / "body_subframes.npy", "w+", dtype=np.float32, shape=prefix + sample.shape)
                    if self.pin_frames is not None:
                        self.pin_subframes = np.empty(prefix + self.pin_frames.shape[1:], dtype=np.float32)
                    if self.tack_frames is not None:
                        self.tack_subframes = np.empty(prefix + self.tack_frames.shape[1:], dtype=np.float32)
                if self.dense_rows:
                    prefix = len(self.dense_rows), len(self.dense_steps)
                    self.dense_body_subframes = np.lib.format.open_memmap(
                        self.tmp_path / "dense_body_subframes.npy", "w+", dtype=np.float32,
                        shape=prefix + sample.shape)
                    if self.pin_frames is not None:
                        self.dense_pin_subframes = np.empty(prefix + self.pin_frames.shape[1:], dtype=np.float32)
                    if self.tack_frames is not None:
                        self.dense_tack_subframes = np.empty(prefix + self.tack_frames.shape[1:], dtype=np.float32)
            if intermediate:
                if dense:
                    self.dense_body_subframes[pose_index] = sample
                    shared = self.shared_steps.get(self.next_subframe)
                    if shared is not None:
                        ordinary = frame - self.start - 1, shared
                        self.body_subframes[ordinary] = sample
                        if pin_samples is not None:
                            self.pin_subframes[ordinary] = pin_samples[pose_index]
                        if tack_samples is not None:
                            self.tack_subframes[ordinary] = tack_samples[pose_index]
                else:
                    self.body_subframes[pose_index] = sample
                self.next_subframe += 1
            else:
                if self.collider_sampler is not None:
                    self.body[pose_index] = sample
                self.next_frame += 1
                self.next_subframe = 0
            self.progress = 0.22 * (frame_number + subframe - self.start + 1) / self.frame_count
            self.message = f"采样碰撞体 · 第 {frame_number + subframe:g}/{self.end} 帧"
            if self.next_frame > self.end:
                self.finish_sampling()
                return
            if time.monotonic() >= deadline:
                return

    def finish_sampling(self):
        self.restore_current_frame()
        if self.skin_guides is not None:
            self.solve_params.update(skin_targets=self.skin_guides, skin_limit=np.float32(self.skin_limit))
        if self.iteration_samples is not None:
            self.solve_params["iterations_by_frame"] = self.iteration_samples
        if self.edge_contact_samples is not None and self.edge_contact_samples[1:].any():
            if not len(self.snapshot.edge_contact_indices):
                raise ValueError(f"请给衣片的 {geometry.EDGE_CONTACT_GROUP} 顶点组分配权重大于 0.5 的顶点")
            self.solve_params["edge_contact_indices"] = self.snapshot.edge_contact_indices
            self.solve_params["edge_contacts_by_frame"] = self.edge_contact_samples
        if self.pin_frames is not None:
            self.solve_params["pin_targets"] = self.pin_frames
        if self.tack_frames is not None:
            self.solve_params["tack_targets"] = self.tack_frames
        if self.body_subframes is not None:
            self.solve_params.update(body_subframe_steps=np.asarray(self.subframe_steps, dtype=np.int32),
                                     body_subframes=self.body_subframes)
            if self.pin_subframes is not None:
                self.solve_params["pin_subframes"] = self.pin_subframes
            if self.tack_subframes is not None:
                self.solve_params["tack_subframes"] = self.tack_subframes
        if self.dense_body_subframes is not None:
            frames = np.fromiter(self.dense_rows, dtype=np.int32) - self.start
            if len(frames) == frames[-1] - frames[0] + 1:
                self.solve_params["dense_range"] = frames[[0, -1]]
            else:
                self.solve_params["dense_frames"] = frames
            self.solve_params["dense_body_subframes"] = self.dense_body_subframes
            if self.dense_pin_subframes is not None:
                self.solve_params["dense_pin_subframes"] = self.dense_pin_subframes
            if self.dense_tack_subframes is not None:
                self.solve_params["dense_tack_subframes"] = self.dense_tack_subframes
        np.savez(self.input_path, **self.snapshot.arrays, **self.solve_params,
                 body_positions=self.body, body_faces=self.body_faces)
        self.solve_params.pop("body_subframes", None)
        self.solve_params.pop("dense_body_subframes", None)
        self.close_body()
        if self.kind == "export":
            destination = self.cache_path.with_suffix(".npz")
            with self.input_path.open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, 1024 ** 2)
            self.settings.last_input = str(destination)
            self.phase = "exported"
            self.progress = 1
            self.message = f"已导出 {self.frame_count} 帧 · {destination.name}"
            return
        options = ("--half-frame-cache",) if self.half_frame_cache else ()
        self.launch("solve", self.input_path, self.output_path, *options)
        self.progress = 0.25
        self.message = f"正在启动 {self.backend_label}"

    def launch(self, *arguments):
        self.proc = services.start(self.connection, self.tmp_path, self.log_path, *arguments)
        self.phase = "worker"
        if self.timer is not None and self.kind != "check":
            # Poll the external worker less often after Blender has finished sampling poses.
            self.set_poll_interval(WORKER_TIMER_INTERVAL)

    def tail_log(self):
        if self.log_path is None or not self.log_path.is_file():
            return ""
        with self.log_path.open("rb") as log_file:
            log_file.seek(max(log_file.seek(0, os.SEEK_END) - 8192, 0))
            lines = [line.strip() for line in log_file.read().decode("utf-8", "replace").splitlines() if line.strip()]
        return lines[-1] if lines else ""

    def advance(self, context):
        if self.cancel_requested:
            self.message = "NeDO 任务已取消"
            return "CANCELLED"
        if self.phase == "prepare":
            self.prepare(context)
        elif self.phase == "sample":
            self.sample(context)
        elif self.phase == "exported":
            return "FINISHED"
        elif self.phase == "worker":
            status = self.proc.poll()
            last_line = self.tail_log()
            if last_line:
                self.message = last_line
                if last_line.startswith("Frame "):
                    current, separator, total = last_line[6:].partition("/")
                    if separator and current.isdecimal() and total.isdecimal() and int(total):
                        self.progress = 0.25 + 0.65 * min(int(current) / int(total), 1.0)
                        self.message = f"{self.backend_label} · 第 {current}/{total} 个样本"
            if status is None:
                return "RUNNING_MODAL"
            if status != 0:
                raise RuntimeError(last_line or f"{self.backend_label} 进程退出，返回码 {status}")
            if self.kind != "check":
                self.bake()
                if self.phase == "guard":
                    return "RUNNING_MODAL"
            self.progress = 1
            return "FINISHED"
        elif self.phase == "guard":
            if not self.guard_next():
                return "RUNNING_MODAL"
            self.progress = 1
            return "FINISHED"
        return "RUNNING_MODAL"

    def bake(self):
        if not self.output_path.is_file():
            raise RuntimeError("求解进程已退出，但未生成结果文件")
        expected_shape = (self.frame_count, len(self.snapshot.arrays["rest"]), 3)
        half_frames = None
        # Verify the archive before NumPy expands any remote data.
        with zipfile.ZipFile(self.output_path) as archive:
            members = archive.infolist()
            if (len(members) > 8 or sum(f.file_size for f in members) > 512 * 1024**2
                    or len({f.filename for f in members}) != len(members)):
                raise ValueError("NeDO 返回的缓存超限或格式有误")
        with np.load(self.output_path, allow_pickle=False) as result:
            positions = result["positions"]
            if positions.shape != expected_shape or not np.issubdtype(positions.dtype, np.floating):
                raise ValueError(f"缓存坐标形状或类型无效 · {positions.shape} {positions.dtype}")
            if any(not np.isfinite(frame).all() for frame in positions):
                raise ValueError("求解结果含无效坐标")
            if self.half_frame_cache:
                if "midpoints" not in result:
                    raise ValueError("求解结果缺少半帧布形")
                half_frames = result["midpoints"]
                expected_half_shape = (self.frame_count - 1, *expected_shape[1:])
                if half_frames.shape != expected_half_shape or half_frames.dtype != positions.dtype:
                    raise ValueError(f"半帧缓存坐标形状或类型无效 · {half_frames.shape} {half_frames.dtype}")
                if any(not np.isfinite(frame).all() for frame in half_frames):
                    raise ValueError("半帧缓存含无效坐标")
            device = str(result["device"].item()) if "device" in result else self.backend_label
        if "nedo_capture_frame" in self.garment:
            fit_validation.check_mesh_motion(self.snapshot.arrays, positions, self.start, half_frames)
        if self.guard_skin:
            self.body = np.load(self.tmp_path / "body.npy", mmap_mode="r", allow_pickle=False)
            self.pending = positions, half_frames, device
            self.guard_stats = []
            self.phase = "guard"
            if self.timer is not None:
                self.set_poll_interval(POSE_TIMER_INTERVAL)
            return
        self.write_cache(positions, half_frames, device)

    def guard_next(self):
        """One frame per modal tick so UI and Esc remain available on long bakes."""
        positions, half_frames, device = self.pending
        row = len(self.guard_stats)
        faces = self.snapshot.arrays["faces"]
        if row and half_frames is not None:
            fit_validation.guard_skin_sample(
                half_frames[row - 1], faces, .5 * (self.skin_guides[row - 1] + self.skin_guides[row]),
                .5 * (self.body[row - 1] + self.body[row]), self.body_faces,
            )
        self.guard_stats.append(fit_validation.guard_skin_sample(
            positions[row], faces, self.skin_guides[row], self.body[row], self.body_faces,
        ))
        self.message = f"贴身穿模复核 · {row + 1}/{self.frame_count}"
        self.progress = .9 + .09 * (row + 1) / self.frame_count
        if row + 1 < self.frame_count:
            return False
        fit_validation.check_mesh_motion(self.snapshot.arrays, positions, self.start, half_frames)
        fixed = sum(int(changed > 0) for changed, _, _ in self.guard_stats)
        hits = [self.start + i for i, (_, a, b) in enumerate(self.guard_stats) if a or b]
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"skin_first_frame": self.start, "fields": ["restored", "body", "self"],
                                  "integer_samples": self.guard_stats}) + "\n")
        self.write_cache(positions, half_frames, device)
        self.message += f" · 局部修正 {fixed} 帧"
        self.message += f" · 仍相交 {len(hits)} 帧，首帧 {hits[0]}" if hits else " · 整数帧未检出相交"
        return True

    def write_cache(self, positions, half_frames, device):
        geometry.write_mdd(self.cache_path, positions, self.fps, self.unit, half_frames=half_frames)
        try:
            output = geometry.add_result(self.view_layer, self.garment, self.snapshot,
                                         positions, self.cache_path, self.start, self.unit,
                                         self.relative_cache, samples_per_frame=2 if self.half_frame_cache else 1,
                                         fit_panels=self.fit_panels, fps=self.fps)
        except Exception:
            self.cache_path.unlink(missing_ok=True)
            raise
        rate_label = "（含半帧）" if self.half_frame_cache else ""
        self.message = f"{output.name} · {self.frame_count} 帧{rate_label} · {device}"

    def restore_current_frame(self):
        if self.restore_frame is not None:
            frame, subframe = self.restore_frame
            self.restore_frame = None
            self.scene.frame_set(frame, subframe=subframe)

    def close_body(self):
        for field in ("body", "body_subframes", "dense_body_subframes"):
            samples = getattr(self, field)
            if isinstance(samples, np.memmap):
                samples.flush()
                samples._mmap.close()
            setattr(self, field, None)

    def close(self):
        global _active_job
        if self.finished:
            return
        self.finished = True
        try:
            if self.proc is not None and self.proc.poll() is None:
                (self.tmp_path / "cancel").touch()
                try:
                    self.proc.wait(timeout=0.7)
                except subprocess.TimeoutExpired:
                    pass
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            if self.timer is not None:
                self.manager.event_timer_remove(self.timer)
                self.timer = None
            try:
                self.restore_current_frame()
            except ReferenceError:
                pass
            self.close_body()
            if self.skin_guides is not None:
                self.skin_guides._mmap.close()
                self.skin_guides = None
            if self.tmp is not None:
                self.tmp.cleanup()
        finally:
            if _active_job is self:
                _active_job = None
