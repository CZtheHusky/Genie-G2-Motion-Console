from __future__ import annotations

import asyncio
import json
import secrets
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .controller import (
    MotionControlService,
    BodyHeightCommand,
    BodyShiftCommand,
    ChassisJogCommand,
    GripperCommand,
    JogCommand,
    JointJogCommand,
    JointPresetRestoreCommand,
    WaistTurnCommand,
)
from .preferences import EefControlBackend, ManualJointBackend
from .video import frame_to_jpeg, multipart_frame, placeholder_jpeg


class ArmSelectionRequest(BaseModel):
    arm: Literal["left", "right"]


class JogRequest(BaseModel):
    arm: Literal["left", "right"]
    axis: Literal["dx", "dy", "dz", "dr", "dp", "dyaw"]
    value: float = Field(..., ge=-1000.0, le=1000.0)
    unit: Literal["mm", "deg"]
    confirm_motion: bool = False


class JointJogRequest(BaseModel):
    joint_name: str
    value: float = Field(..., ge=-1000.0, le=1000.0)
    unit: Literal["deg"]
    confirm_motion: bool = False
    backend: ManualJointBackend | None = None
    allow_unsafe_fallback: bool = False


class BodyHeightRequest(BaseModel):
    value: float = Field(..., ge=-1000.0, le=1000.0)
    unit: Literal["mm"]
    confirm_motion: bool = False
    backend: ManualJointBackend | None = None
    allow_unsafe_fallback: bool = False


class BodyShiftRequest(BaseModel):
    value: float = Field(..., ge=-1000.0, le=1000.0)
    unit: Literal["mm"]
    confirm_motion: bool = False
    backend: ManualJointBackend | None = None
    max_height_drift_m: float | None = Field(None, ge=0.0)
    allow_unsafe_fallback: bool = False


class WaistTurnRequest(BaseModel):
    value: float = Field(..., ge=-1000.0, le=1000.0)
    unit: Literal["deg"]
    confirm_motion: bool = False
    backend: ManualJointBackend | None = None
    allow_unsafe_fallback: bool = False


class GripperRequest(BaseModel):
    arm: Literal["left", "right"]
    opening_percent: float = Field(..., ge=0.0, le=100.0)
    confirm_motion: bool = False
    wait_for_completion: bool = False
    completion_mode: Literal["target", "target_or_stable"] = "target"
    completion_timeout_s: float = Field(10.0, ge=0.5, le=60.0)


class ChassisJogRequest(BaseModel):
    mode: Literal["ackermann", "crab"]
    axis: Literal["x", "y", "yaw"]
    value: float = Field(..., ge=-1000.0, le=1000.0)
    unit: Literal["m", "rad", "deg"]
    confirm_motion: bool = False


class PreferencesRequest(BaseModel):
    active_arm: Literal["left", "right"] | None = None
    linear_presets_mm: list[float] | None = None
    angular_presets_deg: list[float] | None = None
    body_height_presets_mm: list[float] | None = None
    body_shift_presets_mm: list[float] | None = None
    waist_turn_presets_deg: list[float] | None = None
    chassis_distance_presets_m: list[float] | None = None
    chassis_yaw_presets_deg: list[float] | None = None
    chassis_yaw_presets_rad: list[float] | None = None
    selected_linear_step_mm: float | None = Field(None, gt=0.0)
    selected_angular_step_deg: float | None = Field(None, gt=0.0)
    selected_body_height_step_mm: float | None = Field(None, gt=0.0)
    selected_body_shift_step_mm: float | None = Field(None, gt=0.0)
    selected_waist_turn_step_deg: float | None = Field(None, gt=0.0)
    selected_chassis_distance_m: float | None = Field(None, gt=0.0)
    selected_chassis_yaw_deg: float | None = Field(None, gt=0.0)
    selected_chassis_yaw_rad: float | None = Field(None, gt=0.0)
    manual_joint_backend: ManualJointBackend | None = None
    eef_control_backend: EefControlBackend | None = None
    chassis_wheel_align_delay_s: float | None = Field(None, ge=0.0, le=2.0)
    body_shift_max_height_drift_m: float | None = Field(None, ge=0.0)


class JointPresetRestoreRequest(BaseModel):
    preset_name: str
    confirm_motion: bool = False
    include_head: bool = True
    allow_unsafe_fallback: bool = False


class JointPresetSaveRequest(BaseModel):
    label: str


class BackupRestoreRequest(BaseModel):
    payload: dict


class AuthLoginRequest(BaseModel):
    token: str


AUTH_COOKIE_NAME = "robot_motion_console_auth"
AUTH_EXEMPT_PATHS = {"/", "/api/auth/status", "/api/auth/login"}


def _error_detail(exc: Exception) -> object:
    as_dict = getattr(exc, "as_dict", None)
    if callable(as_dict):
        return as_dict()
    return str(exc)


def _configured_auth_token(service: MotionControlService) -> str:
    return str(service.config.auth_token or "").strip()


def _request_authenticated(request: Request, token: str) -> bool:
    if not token:
        return True
    header_token = request.headers.get("x-auth-token", "")
    if header_token and secrets.compare_digest(header_token, token):
        return True
    authorization = request.headers.get("authorization", "")
    prefix = "Bearer "
    if authorization.startswith(prefix) and secrets.compare_digest(authorization[len(prefix) :], token):
        return True
    cookie_token = request.cookies.get(AUTH_COOKIE_NAME, "")
    return bool(cookie_token and secrets.compare_digest(cookie_token, token))


def create_app(service: MotionControlService) -> FastAPI:
    app = FastAPI(title="AgiBot Genie G2 Motion Control UI", version="0.1.0")

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        token = _configured_auth_token(service)
        if not token or request.url.path in AUTH_EXEMPT_PATHS:
            return await call_next(request)
        if _request_authenticated(request, token):
            return await call_next(request)
        return Response(
            content=json.dumps({"detail": "authentication required"}),
            status_code=401,
            media_type="application/json",
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _HTML

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict:
        token = _configured_auth_token(service)
        return {
            "auth_required": bool(token),
            "authenticated": _request_authenticated(request, token),
        }

    @app.post("/api/auth/login")
    def auth_login(request: AuthLoginRequest) -> Response:
        token = _configured_auth_token(service)
        if not token:
            return Response(
                content=json.dumps({"auth_required": False, "authenticated": True}),
                media_type="application/json",
            )
        if not secrets.compare_digest(str(request.token), token):
            raise HTTPException(status_code=401, detail="invalid auth token")
        response = Response(
            content=json.dumps({"auth_required": True, "authenticated": True}),
            media_type="application/json",
        )
        response.set_cookie(
            AUTH_COOKIE_NAME,
            token,
            httponly=True,
            samesite="lax",
        )
        return response

    @app.get("/api/status")
    def status(request: Request) -> dict:
        return service.status(sections=request.query_params.get("sections"))

    @app.get("/api/preferences")
    def preferences() -> dict:
        return service.preferences()

    @app.put("/api/preferences")
    def update_preferences(request: PreferencesRequest) -> dict:
        try:
            return service.update_preferences(
                active_arm=request.active_arm,
                linear_presets_mm=request.linear_presets_mm,
                angular_presets_deg=request.angular_presets_deg,
                body_height_presets_mm=request.body_height_presets_mm,
                body_shift_presets_mm=request.body_shift_presets_mm,
                waist_turn_presets_deg=request.waist_turn_presets_deg,
                chassis_distance_presets_m=request.chassis_distance_presets_m,
                chassis_yaw_presets_deg=request.chassis_yaw_presets_deg,
                chassis_yaw_presets_rad=request.chassis_yaw_presets_rad,
                selected_linear_step_mm=request.selected_linear_step_mm,
                selected_angular_step_deg=request.selected_angular_step_deg,
                selected_body_height_step_mm=request.selected_body_height_step_mm,
                selected_body_shift_step_mm=request.selected_body_shift_step_mm,
                selected_waist_turn_step_deg=request.selected_waist_turn_step_deg,
                selected_chassis_distance_m=request.selected_chassis_distance_m,
                selected_chassis_yaw_deg=request.selected_chassis_yaw_deg,
                selected_chassis_yaw_rad=request.selected_chassis_yaw_rad,
                manual_joint_backend=request.manual_joint_backend,
                eef_control_backend=request.eef_control_backend,
                chassis_wheel_align_delay_s=request.chassis_wheel_align_delay_s,
                body_shift_max_height_drift_m=request.body_shift_max_height_drift_m,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/arm")
    def select_arm(request: ArmSelectionRequest) -> dict:
        try:
            arm = service.set_active_arm(request.arm)
            return {"active_arm": arm}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/jog")
    def jog(request: JogRequest) -> dict:
        try:
            result = service.jog(
                JogCommand(
                    arm=request.arm,
                    axis=request.axis,
                    value=float(request.value),
                    unit=request.unit,
                    confirm_motion=bool(request.confirm_motion),
                )
            )
            return result.as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/chassis-jog")
    def chassis_jog(request: ChassisJogRequest) -> dict:
        try:
            result = service.chassis_jog(
                ChassisJogCommand(
                    mode=request.mode,
                    axis=request.axis,
                    value=float(request.value),
                    unit=request.unit,
                    confirm_motion=bool(request.confirm_motion),
                )
            )
            return result.as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/joint-jog")
    def joint_jog(request: JointJogRequest) -> dict:
        try:
            result = service.joint_jog(
                JointJogCommand(
                    joint_name=request.joint_name,
                    value=float(request.value),
                    unit=request.unit,
                    confirm_motion=bool(request.confirm_motion),
                    backend=request.backend,
                    allow_unsafe_fallback=bool(request.allow_unsafe_fallback),
                )
            )
            return result.as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/body-height-jog")
    def body_height_jog(request: BodyHeightRequest) -> dict:
        try:
            result = service.body_height_jog(
                BodyHeightCommand(
                    value=float(request.value),
                    unit=request.unit,
                    confirm_motion=bool(request.confirm_motion),
                    backend=request.backend,
                    allow_unsafe_fallback=bool(request.allow_unsafe_fallback),
                )
            )
            return result.as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/body-shift-jog")
    def body_shift_jog(request: BodyShiftRequest) -> dict:
        try:
            result = service.body_shift_jog(
                BodyShiftCommand(
                    value=float(request.value),
                    unit=request.unit,
                    confirm_motion=bool(request.confirm_motion),
                    backend=request.backend,
                    max_height_drift_m=request.max_height_drift_m,
                    allow_unsafe_fallback=bool(request.allow_unsafe_fallback),
                )
            )
            return result.as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/waist-turn-jog")
    def waist_turn_jog(request: WaistTurnRequest) -> dict:
        try:
            result = service.waist_turn_jog(
                WaistTurnCommand(
                    value=float(request.value),
                    unit=request.unit,
                    confirm_motion=bool(request.confirm_motion),
                    backend=request.backend,
                    allow_unsafe_fallback=bool(request.allow_unsafe_fallback),
                )
            )
            return result.as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/gripper")
    def gripper(request: GripperRequest) -> dict:
        try:
            result = service.gripper_control(
                GripperCommand(
                    arm=request.arm,
                    opening_percent=float(request.opening_percent),
                    confirm_motion=bool(request.confirm_motion),
                    wait_for_completion=bool(request.wait_for_completion),
                    completion_mode=request.completion_mode,
                    completion_timeout_s=float(request.completion_timeout_s),
                )
            )
            return result.as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.get("/api/joint-presets")
    def joint_presets() -> dict:
        try:
            return service.joint_presets()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/joint-presets/restore")
    def restore_joint_preset(request: JointPresetRestoreRequest) -> dict:
        try:
            result = service.restore_joint_preset(
                JointPresetRestoreCommand(
                    preset_name=request.preset_name,
                    confirm_motion=bool(request.confirm_motion),
                    include_head=bool(request.include_head),
                    allow_unsafe_fallback=bool(request.allow_unsafe_fallback),
                )
            )
            return result.as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/joint-presets/save")
    def save_joint_preset(request: JointPresetSaveRequest) -> dict:
        try:
            return service.save_current_joint_preset(request.label).as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.delete("/api/joint-presets/{preset_name}")
    def delete_joint_preset(preset_name: str) -> dict:
        try:
            return service.delete_joint_preset(preset_name).as_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.get("/api/backup")
    def export_backup() -> Response:
        try:
            backup = service.export_backup()
            filename = str(backup["filename"])
            body = json.dumps(backup["payload"], ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            return Response(
                content=body,
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/backup/restore")
    def restore_backup(request: BackupRestoreRequest) -> dict:
        try:
            return service.restore_backup(request.payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/video-recording/start")
    def start_video_recording() -> dict:
        try:
            return service.start_video_recording()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/video-recording/stop")
    def stop_video_recording() -> dict:
        try:
            return service.stop_video_recording()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.get("/api/video-recording/status")
    def video_recording_status() -> dict:
        try:
            return service.video_recording_status()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    @app.post("/api/emergency-stop")
    def emergency_stop() -> dict:
        try:
            return service.emergency_restart_system_service()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_error_detail(exc)) from exc

    def _stream_video(frame_provider) -> StreamingResponse:
        async def frames():
            while True:
                try:
                    jpeg = frame_to_jpeg(frame_provider())
                except Exception as exc:
                    jpeg = placeholder_jpeg(str(exc))
                yield multipart_frame(jpeg)
                await asyncio.sleep(0.08)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/video")
    async def video() -> StreamingResponse:
        return _stream_video(service.latest_image)

    @app.get("/video/{feed}")
    async def video_feed(feed: str) -> StreamingResponse:
        try:
            service.camera_type_for_feed(feed)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _stream_video(lambda: service.latest_image_for_feed(feed))

    return app


_HTML = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>智元精灵 G2 运动控制台</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #101318;
      --panel: #181d24;
      --panel2: #202630;
      --line: #303846;
      --text: #edf2f7;
      --muted: #9ba7b4;
      --accent: #30bced;
      --danger: #f06666;
      --warn: #ffd166;
      --ok: #59d394;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }
    main {
      display: grid;
      grid-template-columns: minmax(360px, 3fr) minmax(0, 7fr);
      min-height: 100vh;
    }
    aside, section { padding: 18px; }
    aside {
      padding: 14px;
      border-right: 1px solid var(--line);
      background: var(--panel);
      overflow-y: auto;
    }
    .videoPane {
      display: grid;
      grid-template-rows: auto auto auto minmax(0, 1fr);
      align-content: start;
      gap: 10px;
      min-width: 0;
      overflow: hidden;
    }
    .titleRow {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 6px;
      flex-wrap: wrap;
    }
    .titleIdentity {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
      flex: 1 1 auto;
    }
    h1 {
      margin: 0;
      font-size: 20px;
      line-height: 1.2;
      font-weight: 650;
      white-space: nowrap;
    }
    h2 {
      margin: 18px 0 8px;
      font-size: 14px;
      font-weight: 650;
      color: var(--muted);
    }
    .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .titleActions {
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: 6px;
      flex-wrap: wrap;
    }
    .titleActionButton {
      min-height: 32px;
      padding: 6px 8px;
      font-size: 12px;
      white-space: nowrap;
    }
    .physicalEstopButton {
      min-width: 112px;
      font-weight: 700;
      border-color: #3a4655;
      background: #17201b;
      color: var(--ok);
      cursor: default;
      opacity: 1;
    }
    .physicalEstopButton.triggered,
    .physicalEstopButton.fault {
      border-color: rgba(255, 101, 101, 0.88);
      background: #431b1e;
      color: #ffd4d4;
      box-shadow: 0 0 0 2px rgba(255, 101, 101, 0.18);
    }
    .physicalEstopButton.unknown {
      border-color: rgba(246, 200, 95, 0.7);
      background: #332816;
      color: #ffe3a0;
    }
    .batteryRow {
      margin: 0 0 12px;
    }
    .batteryStatus {
      min-height: 32px;
      display: block;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #151a21;
      color: var(--muted);
      padding: 6px 8px;
      font-size: 12px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      width: 100%;
    }
    .chargingIcon {
      color: #f6c85f;
      font-size: 11px;
      margin-left: 1px;
      vertical-align: 1px;
    }
    .dangerActionButton {
      border-color: #a83232;
      background: #8f2020;
      color: #fff;
      font-weight: 700;
    }
    .dangerActionButton:hover {
      background: #b52929;
      border-color: var(--danger);
    }
    .pauseActionButton {
      border-color: #7a8797;
      background: #293241;
      color: var(--text);
      font-weight: 650;
    }
    .pauseActionButton[aria-pressed="true"] {
      border-color: #e6b84f;
      background: #7a5a13;
      color: #fff4cf;
    }
    .recordingActions {
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: 6px;
      flex-wrap: wrap;
    }
    .recordingStatus {
      min-width: 92px;
      color: var(--muted);
      font-size: 12px;
      text-align: right;
    }
    .unlockInline {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
      color: var(--text);
      font-size: 13px;
      font-weight: 600;
    }
    .seg { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; width: 100%; }
    .modeSeg { grid-template-columns: repeat(6, minmax(0, 1fr)); }
    .field {
      min-width: 0;
    }
    .field label {
      display: block;
      margin-bottom: 4px;
    }
    .stepGrid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 8px;
      align-items: end;
    }
    .stepControl {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 36px 36px;
      gap: 6px;
      align-items: center;
    }
    .stepControl button {
      min-width: 0;
      padding-left: 0;
      padding-right: 0;
      font-weight: 700;
    }
    .presetRow {
      display: grid;
      grid-template-columns: minmax(96px, 1fr) auto auto auto auto;
      gap: 6px;
      align-items: end;
    }
    .presetRow button {
      white-space: nowrap;
      min-width: 48px;
    }
    .presetRow .savePresetButton {
      min-width: 96px;
    }
    button {
      border: 1px solid var(--line);
      background: var(--panel2);
      color: var(--text);
      min-height: 38px;
      border-radius: 6px;
      padding: 8px 8px;
      cursor: pointer;
      font-size: 13px;
    }
    button:hover { border-color: var(--accent); }
    button.active { background: #133848; border-color: var(--accent); }
    button.neg { color: #ffb4b4; }
    button.pos { color: #b4ffd1; }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    button.physicalEstopButton:disabled { opacity: 1; cursor: default; }
    label { color: var(--muted); font-size: 13px; }
    input[type="text"], input[type="password"], input[type="number"], select {
      width: 100%;
      border: 1px solid var(--line);
      background: #0d1015;
      color: var(--text);
      border-radius: 6px;
      min-height: 36px;
      padding: 8px 8px;
      font-size: 13px;
    }
    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
    }
    input[type="checkbox"] { width: 18px; height: 18px; }
    .hidden { display: none !important; }
    .authOverlay {
      position: fixed;
      inset: 0;
      z-index: 20;
      display: grid;
      place-items: center;
      background: rgba(6, 8, 12, 0.86);
      padding: 16px;
    }
    .authBox {
      width: min(360px, 100%);
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #111820;
      padding: 16px;
      box-shadow: 0 16px 48px rgba(0, 0, 0, 0.35);
    }
    .authTitle {
      margin: 0 0 12px;
      font-size: 16px;
      font-weight: 650;
    }
    .authForm {
      display: grid;
      gap: 10px;
    }
    .authError {
      min-height: 18px;
      color: #ffb4b4;
      font-size: 12px;
    }
    .modeSeg { margin-bottom: 12px; }
    .eefPose {
      margin-top: 12px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #111820;
      padding: 8px;
    }
    .eefPoseHead {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.3;
      margin-bottom: 6px;
    }
    .eefPoseGrid {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 6px;
    }
    .eefPoseAxis {
      min-width: 0;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #0d1015;
      padding: 6px;
    }
    .eefPoseName {
      display: block;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.2;
    }
    .eefPoseValue {
      display: block;
      margin-top: 2px;
      font: 11px/1.2 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: var(--text);
      white-space: nowrap;
    }
    #axes {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      margin-top: 16px;
    }
    .axis {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #151a21;
      min-width: 0;
      padding: 7px;
    }
    .axisHead {
      display: grid;
      gap: 2px;
      margin-bottom: 6px;
    }
    .axisTitle { font-weight: 650; font-size: 14px; }
    .axisSub { color: var(--muted); font-size: 11px; line-height: 1.2; }
    .buttons {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
    }
    .buttons button {
      min-height: 34px;
      padding: 7px 4px;
      font-size: 12px;
    }
    .jointPanel {
      margin-top: 16px;
    }
    .chassisPanel {
      margin-top: 16px;
    }
    .bodyHeightPanel {
      margin-top: 16px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #151a21;
      padding: 8px;
    }
    .bodyHeightHead {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 6px;
      margin-bottom: 8px;
    }
    .bodyHeightMetric {
      min-width: 0;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #0d1015;
      padding: 6px;
    }
    .bodyHeightName {
      display: block;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.2;
    }
    .bodyHeightValue {
      display: block;
      margin-top: 2px;
      font: 12px/1.2 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: var(--text);
      white-space: nowrap;
    }
    .bodyHeightControls {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
    }
    .bodyHeightControls button {
      min-height: 34px;
      padding: 7px 4px;
      font-size: 12px;
    }
    .chassisModePicker {
      margin-bottom: 8px;
    }
    .chassisControls {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    .chassisAxis {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #151a21;
      min-width: 0;
      padding: 7px;
    }
    .chassisAxisTitle {
      font-weight: 650;
      font-size: 14px;
      margin-bottom: 6px;
    }
    .chassisAxis button {
      min-height: 34px;
      padding: 7px 4px;
      font-size: 12px;
    }
    .jointPanelHead {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
    }
    .jointModeTitle {
      font-weight: 650;
      font-size: 14px;
    }
    .jointGroups {
      display: grid;
      gap: 10px;
    }
    .jointGroup {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #151a21;
      padding: 8px;
      min-width: 0;
    }
    .jointGroupTitle {
      color: var(--muted);
      font-size: 12px;
      font-weight: 650;
      margin-bottom: 6px;
    }
    .jointRows {
      display: grid;
      gap: 6px;
    }
    .jointRow {
      display: grid;
      grid-template-columns: minmax(108px, 1.2fr) minmax(70px, 0.7fr) minmax(46px, 0.45fr) minmax(46px, 0.45fr);
      gap: 6px;
      align-items: center;
    }
    .jointName {
      min-width: 0;
      font-size: 12px;
      color: var(--text);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .jointValue {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #0d1015;
      padding: 7px 6px;
      font: 12px/1.2 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: var(--muted);
      text-align: right;
      white-space: nowrap;
    }
    .jointRow button {
      min-height: 32px;
      padding: 6px 4px;
      font-size: 12px;
    }
    .gripperPanel {
      margin-top: 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #151a21;
      padding: 8px;
    }
    .gripperHead {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 6px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.3;
    }
    .gripperValue {
      font: 12px/1.2 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: var(--text);
      white-space: nowrap;
    }
    .gripperControls {
      display: grid;
      grid-template-columns: minmax(140px, 1fr) 74px;
      gap: 8px;
      align-items: center;
    }
    #gripperOpeningNumber {
      min-height: 34px;
      padding: 7px 8px;
      text-align: right;
    }
    .videoGrid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 680px));
      grid-template-areas:
        "head head"
        "left right";
      gap: 10px;
      align-items: start;
      justify-content: center;
      justify-items: center;
    }
    .videoCard {
      min-width: 0;
      width: 100%;
      max-width: 680px;
    }
    .videoCard.head {
      grid-area: head;
      max-width: 820px;
      justify-self: center;
    }
    .videoCard.left { grid-area: left; }
    .videoCard.right { grid-area: right; }
    .feedLabel {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.3;
      margin-bottom: 4px;
    }
    .feedTitle {
      display: flex;
      align-items: baseline;
      gap: 8px;
      min-width: 0;
    }
    .feedName {
      color: var(--text);
      font-weight: 650;
    }
    .feedToggle {
      min-height: 26px;
      padding: 4px 8px;
      width: auto;
      flex: 0 0 auto;
      font-size: 12px;
    }
    .videoCanvas {
      position: relative;
      width: 100%;
      background: #06080b;
      border: 1px solid var(--line);
      border-radius: 6px;
      overflow: hidden;
    }
    .videoCanvas.headCanvas { aspect-ratio: 640 / 400; }
    .videoCanvas.handCanvas { aspect-ratio: 1280 / 1056; }
    .camera {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .videoDisabledState .camera {
      display: none;
    }
    .videoDisabled {
      position: absolute;
      inset: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--muted);
      font-size: 13px;
      background: #06080b;
    }
    .viewSwitch {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 3px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #11161d;
    }
    .viewButton {
      min-height: 28px;
      padding: 5px 10px;
      width: auto;
      border: 0;
      background: transparent;
      color: var(--muted);
      font-size: 13px;
    }
    .viewButton.active {
      background: var(--accent);
      color: #041019;
    }
    .diagnosticsPanel {
      display: grid;
      gap: 10px;
    }
    .diagnosticSummary {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      background: #11161d;
    }
    .diagnosticSeverity {
      font-weight: 750;
    }
    .diagnosticSeverity.ok { color: var(--ok); }
    .diagnosticSeverity.warning { color: var(--warn); }
    .diagnosticSeverity.error { color: var(--danger); }
    .diagnosticGroup {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #11161d;
      overflow: hidden;
    }
    .diagnosticGroupHead {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      padding: 9px 10px;
      border-bottom: 1px solid var(--line);
      color: var(--text);
      font-weight: 650;
    }
    .diagnosticGroupBody {
      padding: 10px;
      overflow: auto;
    }
    .diagnosticIssueList {
      display: grid;
      gap: 6px;
    }
    .diagnosticIssue {
      display: grid;
      grid-template-columns: 64px minmax(88px, 120px) minmax(0, 1fr) minmax(0, 1fr) minmax(70px, auto);
      gap: 8px;
      align-items: start;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 7px 8px;
      background: #151a21;
      font-size: 12px;
    }
    .diagnosticIssue span {
      min-width: 0;
      overflow-wrap: anywhere;
    }
    .diagnosticIssueHeader {
      border-color: transparent;
      background: transparent;
      color: var(--muted);
      font-weight: 650;
      padding-top: 0;
      padding-bottom: 0;
    }
    .diagnosticIssue.error {
      border-color: rgba(255, 107, 107, 0.45);
      background: rgba(255, 107, 107, 0.10);
    }
    .diagnosticIssue.warning {
      border-color: rgba(255, 210, 102, 0.45);
      background: rgba(255, 210, 102, 0.10);
    }
    .diagnosticTable {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      line-height: 1.35;
    }
    .diagnosticTable th,
    .diagnosticTable td {
      border-bottom: 1px solid rgba(119, 131, 148, 0.18);
      padding: 5px 6px;
      text-align: left;
      vertical-align: top;
      white-space: nowrap;
    }
    .diagnosticTable th {
      color: var(--muted);
      font-weight: 650;
    }
    .diagnosticTable td:last-child {
      white-space: normal;
    }
    .diagnosticRowError {
      background: rgba(255, 107, 107, 0.12);
    }
    .diagnosticMuted {
      color: var(--muted);
      font-size: 12px;
    }
    .status {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      white-space: pre-wrap;
      font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: #d5dde8;
      max-height: 130px;
      overflow: auto;
    }
    .lastResult {
      background: #111820;
      border-color: #365266;
      min-height: 88px;
      max-height: 170px;
    }
    .presetDetail {
      margin-top: 8px;
      max-height: 110px;
    }
    .warn { color: var(--danger); }
    .ok { color: var(--ok); }
    @media (max-width: 1100px) {
      main { grid-template-columns: 1fr; }
      aside { border-right: none; border-bottom: 1px solid var(--line); }
      #axes { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .videoPane { overflow: visible; }
    }
    @media (max-width: 620px) {
      #axes { grid-template-columns: 1fr; }
      .chassisControls { grid-template-columns: 1fr; }
      .bodyHeightHead { grid-template-columns: 1fr; }
      .gripperControls { grid-template-columns: 1fr 74px; }
      .presetRow {
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }
      .presetSelectField {
        grid-column: 1 / -1;
      }
      .presetRow button {
        min-width: 0;
        padding-left: 6px;
        padding-right: 6px;
      }
      .jointRow {
        grid-template-columns: 1fr 78px 52px 52px;
      }
      .videoGrid {
        grid-template-columns: 1fr;
        grid-template-areas: "head" "left" "right";
      }
      .videoCard, .videoCard.head { max-width: 680px; }
    }
  </style>
</head>
<body>
<div id="authOverlay" class="authOverlay hidden">
  <div class="authBox">
    <div class="authTitle">访问认证</div>
    <div class="authForm">
      <label for="authTokenInput">Auth token</label>
      <input id="authTokenInput" type="password" autocomplete="current-password" onkeydown="handleAuthKeydown(event)" />
      <button id="authLoginButton" onclick="submitAuthToken()">登录</button>
      <div id="authError" class="authError"></div>
    </div>
  </div>
</div>
<main>
  <aside>
    <div class="titleRow">
      <div class="titleIdentity">
        <h1 id="consoleTitle">智元精灵 G2 运动控制台</h1>
      </div>
      <div class="titleActions">
        <button id="physicalEstopStatusButton" class="titleActionButton physicalEstopButton unknown" disabled title="急停状态未知">急停未知</button>
        <button id="emergencyStopButton" class="titleActionButton dangerActionButton" onclick="emergencyStop()">在线急停</button>
        <button id="communicationPauseButton" class="titleActionButton pauseActionButton" onclick="toggleRobotCommunicationPause()" aria-pressed="false">暂停通信</button>
        <button class="titleActionButton" data-preset-button="true" onclick="backupPresets()">备份预设</button>
        <button class="titleActionButton" data-preset-button="true" onclick="selectBackupRestoreFile()">恢复备份</button>
        <input id="backupRestoreInput" class="hidden" type="file" accept="application/json,.json" onchange="restoreBackupFromFile()" />
        <label class="unlockInline" for="unlock" title="服务仍需以 --enable-motion 启动">
          <input id="unlock" type="checkbox" onchange="handleUnlockChange()" />
          <span>运动解锁</span>
        </label>
      </div>
    </div>
    <div class="batteryRow">
      <span id="batteryStatus" class="batteryStatus">电池 --</span>
    </div>
    <div class="seg modeSeg">
      <button id="eefModeButton" class="active" onclick="setControlMode('eef')">EEF 控制</button>
      <button id="jointModeButton" onclick="setControlMode('joint')">关节位置控制</button>
      <button id="chassisModeButton" onclick="setControlMode('chassis')">底盘控制</button>
      <button id="heightModeButton" onclick="setControlMode('height')">高度控制</button>
      <button id="bodyShiftModeButton" onclick="setControlMode('bodyShift')">前后控制</button>
      <button id="waistTurnModeButton" onclick="setControlMode('waistTurn')">转动控制</button>
    </div>
    <div class="seg eefModeOnly">
      <button id="leftArm" class="active" onclick="setArm('left')">左臂</button>
      <button id="rightArm" onclick="setArm('right')">右臂</button>
    </div>
    <div class="field eefModeOnly">
      <label for="eefControlBackendSelect">EEF 控制链路</label>
      <select id="eefControlBackendSelect" onchange="saveStepPreferences()">
        <option value="eef-delta" title="直接末端增量控制">直接末端增量控制</option>
        <option value="planner" title="规划器末端控制">规划器末端控制</option>
        <option value="strict-motion-plan" title="笛卡尔线性控制">笛卡尔线性控制</option>
      </select>
    </div>
    <div class="field manualBackendModeOnly hidden">
      <label for="manualJointBackendSelect">手动控制链路</label>
      <select id="manualJointBackendSelect" onchange="saveStepPreferences()">
        <option value="wireless-joint-position" title="默认关节控制">默认关节控制</option>
        <option value="legacy-planner" title="兼容规划器关节控制">兼容规划器关节控制</option>
      </select>
    </div>
    <div class="eefPose eefModeOnly">
      <div class="eefPoseHead">
        <span>当前 EEF 位姿</span>
        <span>base_link · RPY deg</span>
      </div>
      <div class="eefPoseGrid">
        <div class="eefPoseAxis"><span class="eefPoseName">X</span><span id="eefX" class="eefPoseValue">--</span></div>
        <div class="eefPoseAxis"><span class="eefPoseName">Y</span><span id="eefY" class="eefPoseValue">--</span></div>
        <div class="eefPoseAxis"><span class="eefPoseName">Z</span><span id="eefZ" class="eefPoseValue">--</span></div>
        <div class="eefPoseAxis"><span class="eefPoseName">Roll</span><span id="eefRoll" class="eefPoseValue">--</span></div>
        <div class="eefPoseAxis"><span class="eefPoseName">Pitch</span><span id="eefPitch" class="eefPoseValue">--</span></div>
        <div class="eefPoseAxis"><span class="eefPoseName">Yaw</span><span id="eefYaw" class="eefPoseValue">--</span></div>
      </div>
    </div>

    <h2>按钮步长</h2>
    <div class="stepGrid eefJointModeOnly">
      <div class="field eefModeOnly">
        <label for="linearStepSelect">平移步长 mm</label>
        <div class="stepControl">
          <select id="linearStepSelect" onchange="saveStepPreferences()"></select>
          <button data-preset-button="true" title="新增平移步长" onclick="addCustomStep('linear')">+</button>
          <button data-preset-button="true" title="删除当前平移步长" onclick="deleteCurrentStep('linear')">-</button>
        </div>
      </div>
      <div class="field">
        <label for="angularStepSelect">旋转步长 deg</label>
        <div class="stepControl">
          <select id="angularStepSelect" onchange="saveStepPreferences()"></select>
          <button data-preset-button="true" title="新增旋转步长" onclick="addCustomStep('angular')">+</button>
          <button data-preset-button="true" title="删除当前旋转步长" onclick="deleteCurrentStep('angular')">-</button>
        </div>
      </div>
    </div>
    <div class="stepGrid chassisModeOnly hidden">
      <div class="field">
        <label for="chassisDistanceStepSelect">底盘平移步长 m</label>
        <div class="stepControl">
          <select id="chassisDistanceStepSelect" onchange="saveStepPreferences()"></select>
          <button data-preset-button="true" title="新增底盘平移步长" onclick="addCustomStep('chassisDistance')">+</button>
          <button data-preset-button="true" title="删除当前底盘平移步长" onclick="deleteCurrentStep('chassisDistance')">-</button>
        </div>
      </div>
      <div class="field">
        <label for="chassisYawStepSelect">底盘转向步长 deg</label>
        <div class="stepControl">
          <select id="chassisYawStepSelect" onchange="saveStepPreferences()"></select>
          <button data-preset-button="true" title="新增底盘转向步长" onclick="addCustomStep('chassisYaw')">+</button>
          <button data-preset-button="true" title="删除当前底盘转向步长" onclick="deleteCurrentStep('chassisYaw')">-</button>
        </div>
      </div>
      <div class="field">
        <label for="chassisWheelAlignDelayInput">轮子预对齐 s</label>
        <input id="chassisWheelAlignDelayInput" type="number" min="0" max="2" step="0.05" value="0" title="只在 twist-pulse 底盘后端生效" onchange="saveStepPreferences()" />
      </div>
    </div>
    <div class="stepGrid heightModeOnly hidden">
      <div class="field">
        <label for="bodyHeightStepSelect">高度步长 mm</label>
        <div class="stepControl">
          <select id="bodyHeightStepSelect" onchange="saveStepPreferences()"></select>
          <button data-preset-button="true" title="新增高度步长" onclick="addCustomStep('bodyHeight')">+</button>
          <button data-preset-button="true" title="删除当前高度步长" onclick="deleteCurrentStep('bodyHeight')">-</button>
        </div>
      </div>
    </div>
    <div class="stepGrid bodyShiftModeOnly hidden">
      <div class="field">
        <label for="bodyShiftStepSelect">前后步长 mm</label>
        <div class="stepControl">
          <select id="bodyShiftStepSelect" onchange="saveStepPreferences()"></select>
          <button data-preset-button="true" title="新增前后步长" onclick="addCustomStep('bodyShift')">+</button>
          <button data-preset-button="true" title="删除当前前后步长" onclick="deleteCurrentStep('bodyShift')">-</button>
        </div>
      </div>
      <div class="field">
        <label for="bodyShiftMaxHeightDriftInput">最大高度漂移 m</label>
        <input id="bodyShiftMaxHeightDriftInput" type="number" min="0" max="1" step="0.005" value="0.08" title="前后控制允许的最大高度变化；0 表示严格保持当前高度" onchange="saveStepPreferences()" />
      </div>
    </div>
    <div class="stepGrid waistTurnModeOnly hidden">
      <div class="field">
        <label for="waistTurnStepSelect">转动步长 deg</label>
        <div class="stepControl">
          <select id="waistTurnStepSelect" onchange="saveStepPreferences()"></select>
          <button data-preset-button="true" title="新增转动步长" onclick="addCustomStep('waistTurn')">+</button>
          <button data-preset-button="true" title="删除当前转动步长" onclick="deleteCurrentStep('waistTurn')">-</button>
        </div>
      </div>
    </div>

    <h2>上半身预设</h2>
    <div class="presetRow">
      <div class="field presetSelectField">
        <select id="jointPresetSelect" onchange="renderJointPresetDetail()"></select>
      </div>
      <button data-preset-button="true" onclick="restoreJointPreset(false)">预览</button>
      <button data-preset-button="true" onclick="restoreJointPreset(true)">恢复</button>
      <button class="savePresetButton" data-preset-button="true" onclick="saveCurrentJointPreset()">保存当前姿态</button>
      <button id="deletePresetButton" data-preset-button="true" onclick="deleteSelectedJointPreset()" disabled>删除</button>
    </div>
    <pre id="jointPresetDetail" class="status presetDetail">loading...</pre>

    <div id="axes" class="eefModeOnly"></div>
    <div class="gripperPanel eefModeOnly">
      <div class="gripperHead">
        <span>夹爪开合度</span>
        <span id="gripperCurrentValue" class="gripperValue">--</span>
      </div>
      <div class="gripperControls">
        <input id="gripperOpeningInput" type="range" min="0" max="100" step="1" value="50" oninput="syncGripperFromSlider()" onchange="queueGripperOpeningSubmit()" />
        <input id="gripperOpeningNumber" type="number" min="0" max="100" step="1" value="50" oninput="syncGripperFromNumber()" onchange="queueGripperOpeningSubmit()" />
      </div>
    </div>
    <div id="jointPanel" class="jointPanel jointModeOnly hidden">
      <div class="jointPanelHead">
        <div class="jointModeTitle" id="jointViewTitle">躯干关节</div>
        <button onclick="toggleJointView()" id="jointViewToggle">切换到手臂</button>
      </div>
      <div id="jointControls" class="jointGroups"></div>
    </div>
    <div id="chassisPanel" class="chassisPanel chassisModeOnly hidden">
      <div class="seg chassisModePicker">
        <button id="ackermannButton" class="active" onclick="setChassisMode('ackermann')">阿克曼</button>
        <button id="crabButton" onclick="setChassisMode('crab')">蟹行</button>
      </div>
      <div id="chassisControls" class="chassisControls"></div>
    </div>
    <div id="bodyHeightPanel" class="bodyHeightPanel heightModeOnly hidden">
      <div class="bodyHeightHead">
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">当前高度</span>
          <span id="bodyHeightCurrent" class="bodyHeightValue">--</span>
        </div>
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">可用范围</span>
          <span id="bodyHeightRange" class="bodyHeightValue">--</span>
        </div>
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">曲线状态</span>
          <span id="bodyHeightCurveState" class="bodyHeightValue">--</span>
        </div>
      </div>
      <div class="bodyHeightControls">
        <button id="bodyHeightDownButton" class="neg" data-body-height-button="true" onclick="bodyHeightJog(-selectedBodyHeightStep)">下降</button>
        <button id="bodyHeightUpButton" class="pos" data-body-height-button="true" onclick="bodyHeightJog(selectedBodyHeightStep)">上升</button>
      </div>
    </div>
    <div id="bodyShiftPanel" class="bodyHeightPanel bodyShiftModeOnly hidden">
      <div class="bodyHeightHead">
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">当前前后位置</span>
          <span id="bodyShiftCurrentX" class="bodyHeightValue">--</span>
        </div>
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">当前高度</span>
          <span id="bodyShiftCurrentHeight" class="bodyHeightValue">--</span>
        </div>
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">竖直状态</span>
          <span id="bodyShiftUprightState" class="bodyHeightValue">--</span>
        </div>
      </div>
      <div class="bodyHeightControls">
        <button id="bodyShiftBackwardButton" class="neg" data-body-shift-button="true" onclick="bodyShiftJog(-selectedBodyShiftStep)">后移</button>
        <button id="bodyShiftForwardButton" class="pos" data-body-shift-button="true" onclick="bodyShiftJog(selectedBodyShiftStep)">前移</button>
      </div>
    </div>
    <div id="waistTurnPanel" class="bodyHeightPanel waistTurnModeOnly hidden">
      <div class="bodyHeightHead">
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">当前腰部转角</span>
          <span id="waistTurnCurrent" class="bodyHeightValue">--</span>
        </div>
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">控制关节</span>
          <span id="waistTurnJoint" class="bodyHeightValue">--</span>
        </div>
        <div class="bodyHeightMetric">
          <span class="bodyHeightName">手臂终点</span>
          <span id="waistTurnArmRestore" class="bodyHeightValue">--</span>
        </div>
      </div>
      <div class="bodyHeightControls">
        <button id="waistTurnRightButton" class="neg" data-waist-turn-button="true" onclick="waistTurnJog(-selectedWaistTurnStep)">右转</button>
        <button id="waistTurnLeftButton" class="pos" data-waist-turn-button="true" onclick="waistTurnJog(selectedWaistTurnStep)">左转</button>
      </div>
    </div>
  </aside>

  <section class="videoPane">
    <div class="row" style="justify-content:space-between;">
      <div>
        <div style="font-weight:650;">视频预览 / 诊断</div>
      </div>
      <div class="recordingActions">
        <div class="viewSwitch" role="tablist" aria-label="右侧视图">
          <button id="videoViewButton" class="viewButton active" onclick="setRightPaneView('video')" role="tab" aria-selected="true">视频预览</button>
          <button id="diagnosticsViewButton" class="viewButton" onclick="setRightPaneView('diagnostics')" role="tab" aria-selected="false">诊断</button>
        </div>
        <span id="videoRecordingStatus" class="recordingStatus">未录制</span>
        <button id="allVideoToggle" onclick="toggleAllVideoFeeds()" aria-pressed="true">开启全部预览</button>
        <button id="startRecordingButton" onclick="startVideoRecording()">开始录制</button>
        <button id="stopRecordingButton" onclick="stopVideoRecording()" disabled>停止录制</button>
        <button onclick="refreshStatus()">刷新状态</button>
      </div>
    </div>
    <div id="videoPreviewView">
      <div class="videoGrid">
        <div class="videoCard head">
          <div class="feedLabel">
            <span class="feedTitle"><span class="feedName">头顶</span><span id="headCameraType">kHeadColor</span></span>
            <button id="headVideoToggle" class="feedToggle" onclick="toggleVideoFeed('head')" aria-pressed="true">开启</button>
          </div>
          <div id="headVideoCanvas" class="videoCanvas headCanvas videoDisabledState">
            <img id="headCamera" class="camera" data-feed-src="/video/head" width="640" height="400" alt="head camera preview" />
            <div id="headVideoDisabled" class="videoDisabled">预览已关闭</div>
          </div>
        </div>
        <div class="videoCard left">
          <div class="feedLabel">
            <span class="feedTitle"><span class="feedName">左手</span><span id="leftCameraType">kHandLeftColor</span></span>
            <button id="leftVideoToggle" class="feedToggle" onclick="toggleVideoFeed('left')" aria-pressed="true">开启</button>
          </div>
          <div id="leftVideoCanvas" class="videoCanvas handCanvas videoDisabledState">
            <img id="leftCamera" class="camera" data-feed-src="/video/left" width="1280" height="1056" alt="left hand camera preview" />
            <div id="leftVideoDisabled" class="videoDisabled">预览已关闭</div>
          </div>
        </div>
        <div class="videoCard right">
          <div class="feedLabel">
            <span class="feedTitle"><span class="feedName">右手</span><span id="rightCameraType">kHandRightColor</span></span>
            <button id="rightVideoToggle" class="feedToggle" onclick="toggleVideoFeed('right')" aria-pressed="true">开启</button>
          </div>
          <div id="rightVideoCanvas" class="videoCanvas handCanvas videoDisabledState">
            <img id="rightCamera" class="camera" data-feed-src="/video/right" width="1280" height="1056" alt="right hand camera preview" />
            <div id="rightVideoDisabled" class="videoDisabled">预览已关闭</div>
          </div>
        </div>
      </div>
    </div>
    <div id="diagnosticsView" class="diagnosticsPanel hidden">
      <div class="diagnosticSummary">
        <div>
          <div id="diagnosticsSeverity" class="diagnosticSeverity warning">等待诊断数据</div>
          <div id="diagnosticsUpdatedAt" class="diagnosticMuted">--</div>
        </div>
        <div id="diagnosticsCounts" class="diagnosticMuted">--</div>
      </div>
      <div class="diagnosticGroup">
        <div class="diagnosticGroupHead"><span>当前问题</span><span id="diagnosticIssueCount" class="diagnosticMuted">--</span></div>
        <div id="diagnosticIssues" class="diagnosticGroupBody diagnosticIssueList"></div>
      </div>
      <div class="diagnosticGroup">
        <div class="diagnosticGroupHead"><span>急停</span><span id="diagnosticPhysicalEstopStatus" class="diagnosticMuted">--</span></div>
        <div id="diagnosticPhysicalEstop" class="diagnosticGroupBody"></div>
      </div>
      <div class="diagnosticGroup">
        <div class="diagnosticGroupHead"><span>全身状态</span><span id="diagnosticWholeBodyStatus" class="diagnosticMuted">--</span></div>
        <div id="diagnosticWholeBody" class="diagnosticGroupBody"></div>
      </div>
      <div class="diagnosticGroup">
        <div class="diagnosticGroupHead"><span>上半身关节</span><span id="diagnosticUpperBodyStatus" class="diagnosticMuted">--</span></div>
        <div id="diagnosticUpperBody" class="diagnosticGroupBody"></div>
      </div>
      <div class="diagnosticGroup">
        <div class="diagnosticGroupHead"><span>底盘关节</span><span id="diagnosticChassisJointStatus" class="diagnosticMuted">--</span></div>
        <div id="diagnosticChassisJoints" class="diagnosticGroupBody"></div>
      </div>
      <div class="diagnosticGroup">
        <div class="diagnosticGroupHead"><span>底盘电源</span><span id="diagnosticChassisPowerStatus" class="diagnosticMuted">--</span></div>
        <div id="diagnosticChassisPower" class="diagnosticGroupBody"></div>
      </div>
      <div class="diagnosticGroup">
        <div class="diagnosticGroupHead"><span>PNC任务</span><span id="diagnosticPncStatus" class="diagnosticMuted">--</span></div>
        <div id="diagnosticPncTask" class="diagnosticGroupBody"></div>
      </div>
    </div>
    <div>
      <div style="font-weight:650;margin-bottom:6px;">最近一次控制结果</div>
      <pre id="lastResult" class="status lastResult">尚未执行控制</pre>
    </div>
    <pre id="status" class="status">loading...</pre>
  </section>
</main>

<script>
let activeArm = "left";
let statusPayload = null;
let jogInFlight = false;
let jointPresetInFlight = false;
let gripperInFlight = false;
let recordingInFlight = false;
let emergencyStopInFlight = false;
let pendingGripperOpening = null;
let gripperOpeningSyncedArm = null;
let jointPresets = [];
let stepConfig = null;
let preferencesLoaded = false;
let linearStepOptions = [];
let angularStepOptions = [];
let bodyHeightStepOptions = [];
let bodyShiftStepOptions = [];
let waistTurnStepOptions = [];
let chassisDistanceOptions = [];
let chassisYawOptions = [];
let selectedGripperOpening = 50;
let selectedLinearStep = null;
let selectedAngularStep = null;
let selectedBodyHeightStep = null;
let selectedBodyShiftStep = null;
let selectedWaistTurnStep = null;
let selectedChassisDistance = null;
let selectedChassisYaw = null;
let selectedChassisWheelAlignDelay = 0;
let selectedBodyShiftMaxHeightDrift = 0.08;
let manualJointBackend = "wireless-joint-position";
let eefControlBackend = "eef-delta";
let controlMode = "eef";
let jointView = "torso";
let chassisMode = "ackermann";
let authRequired = false;
let appBooted = false;
let refreshStatusTimer = null;
let diagnosticsStatusTimer = null;
let robotCommunicationPaused = false;
let videoFeedEnabledBeforePause = null;
const STATUS_REFRESH_INTERVAL_MS = 2500;
const DIAGNOSTICS_REFRESH_INTERVAL_MS = 7500;
const videoFeeds = {
  head: {imgId: "headCamera", canvasId: "headVideoCanvas", buttonId: "headVideoToggle", disabledId: "headVideoDisabled"},
  left: {imgId: "leftCamera", canvasId: "leftVideoCanvas", buttonId: "leftVideoToggle", disabledId: "leftVideoDisabled"},
  right: {imgId: "rightCamera", canvasId: "rightVideoCanvas", buttonId: "rightVideoToggle", disabledId: "rightVideoDisabled"},
};
let videoFeedEnabled = {head: false, left: false, right: false};
let rightPaneView = "video";
let videoFeedEnabledBeforeDiagnostics = null;

function pageHidden() {
  return document.visibilityState === "hidden";
}

function setAuthOverlayVisible(visible) {
  const overlay = document.getElementById("authOverlay");
  if (overlay) overlay.classList.toggle("hidden", !visible);
  if (visible) {
    setJogButtonsDisabled(true);
    setTimeout(() => document.getElementById("authTokenInput")?.focus(), 0);
  }
}

function setAuthError(message) {
  const node = document.getElementById("authError");
  if (node) node.textContent = message || "";
}

async function checkAuthStatus() {
  const res = await fetch("/api/auth/status").catch(err => ({ok: false, networkError: err}));
  if (res.networkError) {
    setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
    return false;
  }
  const payload = await res.json().catch(() => ({}));
  authRequired = Boolean(payload.auth_required);
  const authenticated = !authRequired || Boolean(payload.authenticated);
  setAuthOverlayVisible(authRequired && !authenticated);
  return authenticated;
}

function handleAuthKeydown(event) {
  if (event.key === "Enter") {
    event.preventDefault();
    submitAuthToken();
  }
}

async function submitAuthToken() {
  const input = document.getElementById("authTokenInput");
  const button = document.getElementById("authLoginButton");
  const token = (input?.value || "").trim();
  if (!token) {
    setAuthError("请输入 auth token");
    return;
  }
  if (button) button.disabled = true;
  setAuthError("");
  const res = await fetch("/api/auth/login", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({token})
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setAuthError(String(res.networkError));
      return;
    }
    if (!res.ok) {
      setAuthError("auth token 无效");
      return;
    }
    if (input) input.value = "";
    setAuthOverlayVisible(false);
    await bootAuthenticated();
  } finally {
    if (button) button.disabled = false;
  }
}

const presetOrder = [
  "initial_pose.stand",
  "initial_pose.kneel",
  "initial_pose.standard"
];
const presetDisplayNames = {
  "initial_pose.stand": "完全站立",
  "initial_pose.kneel": "完全蹲下",
  "initial_pose.standard": "标准姿态",
};

const gripperJointByArm = {
  left: "idx31_gripper_l_inner_joint1",
  right: "idx71_gripper_r_inner_joint1",
};
const gripperOpenRad = -0.785;
const gripperClosedRad = 0.0;

const axisDefs = [
  ["dx", "X 平移", "base +X / -X", "mm", "linear"],
  ["dy", "Y 平移", "base +Y / -Y", "mm", "linear"],
  ["dz", "Z 平移", "base +Z / -Z", "mm", "linear"],
  ["dr", "Roll", "Roll + / -", "deg", "angular"],
  ["dp", "Pitch", "Pitch + / -", "deg", "angular"],
  ["dyaw", "Yaw", "Yaw + / -", "deg", "angular"],
];

const jointGroups = {
  torso: [
    ["头部", [
      ["idx11_head_joint1", "Head J1"],
      ["idx12_head_joint2", "Head J2"],
      ["idx13_head_joint3", "Head J3"],
    ]],
    ["躯干", [
      ["idx01_body_joint1", "Body J1"],
      ["idx02_body_joint2", "Body J2"],
      ["idx03_body_joint3", "Body J3"],
      ["idx04_body_joint4", "Body J4"],
      ["idx05_body_joint5", "Body J5"],
    ]],
  ],
  arms: [
    ["左臂", [
      ["idx21_arm_l_joint1", "Left Arm J1"],
      ["idx22_arm_l_joint2", "Left Arm J2"],
      ["idx23_arm_l_joint3", "Left Arm J3"],
      ["idx24_arm_l_joint4", "Left Arm J4"],
      ["idx25_arm_l_joint5", "Left Arm J5"],
      ["idx26_arm_l_joint6", "Left Arm J6"],
      ["idx27_arm_l_joint7", "Left Arm J7"],
    ]],
    ["右臂", [
      ["idx61_arm_r_joint1", "Right Arm J1"],
      ["idx62_arm_r_joint2", "Right Arm J2"],
      ["idx63_arm_r_joint3", "Right Arm J3"],
      ["idx64_arm_r_joint4", "Right Arm J4"],
      ["idx65_arm_r_joint5", "Right Arm J5"],
      ["idx66_arm_r_joint6", "Right Arm J6"],
      ["idx67_arm_r_joint7", "Right Arm J7"],
    ]],
  ],
};

const chassisDefs = {
  ackermann: [
    ["x", "前后", "distance", "m", [["后退", -1], ["前进", 1]]],
    ["yaw", "转向", "yaw", "deg", [["左转", 1], ["右转", -1]]],
  ],
  crab: [
    ["x", "前后", "distance", "m", [["后退", -1], ["前进", 1]]],
    ["y", "左右蟹行", "distance", "m", [["左移", 1], ["右移", -1]]],
  ],
};

function numberLabel(value) {
  return Number(value).toString();
}

function integerDegree(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) && numeric > 0 ? Math.round(numeric) : NaN;
}

function degreeLabelFromRad(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${(numeric * 180 / Math.PI).toFixed(2)}°` : "--";
}

function signedDegreeLabelFromRad(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "--";
  const degrees = numeric * 180 / Math.PI;
  let normalized = ((degrees + 180) % 360 + 360) % 360 - 180;
  if (Math.abs(normalized + 180) < 1e-9 && degrees > 0) normalized = 180;
  return `${normalized.toFixed(2)}°`;
}

function meterLabel(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${numeric.toFixed(4)} m` : "--";
}

function millimeterLabelFromMeter(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${(numeric * 1000).toFixed(1)} mm` : "--";
}

function radLabel(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${numeric.toFixed(3)} rad` : "--";
}

function clampPercent(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return selectedGripperOpening;
  return Math.min(100, Math.max(0, numeric));
}

function openingPercentToGripperRad(openingPercent) {
  const percent = clampPercent(openingPercent);
  return gripperClosedRad + (percent / 100) * (gripperOpenRad - gripperClosedRad);
}

function gripperRadToOpeningPercent(positionRad) {
  const numeric = Number(positionRad);
  const span = gripperOpenRad - gripperClosedRad;
  if (!Number.isFinite(numeric) || Math.abs(span) < 1e-12) return NaN;
  return Math.min(100, Math.max(0, (numeric - gripperClosedRad) / span * 100));
}

function quatToRpyRad(quat) {
  if (!Array.isArray(quat) || quat.length < 4) return [NaN, NaN, NaN];
  const x = Number(quat[0]);
  const y = Number(quat[1]);
  const z = Number(quat[2]);
  const w = Number(quat[3]);
  if (![x, y, z, w].every(Number.isFinite)) return [NaN, NaN, NaN];
  const sinr = 2 * (w * x + y * z);
  const cosr = 1 - 2 * (x * x + y * y);
  const roll = Math.atan2(sinr, cosr);
  const sinp = 2 * (w * y - z * x);
  const pitch = Math.abs(sinp) >= 1 ? Math.sign(sinp) * Math.PI / 2 : Math.asin(sinp);
  const siny = 2 * (w * z + x * y);
  const cosy = 1 - 2 * (y * y + z * z);
  const yaw = Math.atan2(siny, cosy);
  return [roll, pitch, yaw];
}

function currentGripperJointName() {
  return gripperJointByArm[activeArm] || gripperJointByArm.left;
}

function setGripperOpeningValue(value) {
  selectedGripperOpening = clampPercent(value);
  document.getElementById("gripperOpeningInput").value = selectedGripperOpening.toFixed(0);
  document.getElementById("gripperOpeningNumber").value = selectedGripperOpening.toFixed(0);
  updateGripperStatus(statusPayload || {});
}

function syncGripperOpeningFromStatus(payload) {
  if (gripperInFlight || pendingGripperOpening !== null || gripperOpeningSyncedArm === activeArm) return false;
  const positions = (payload && payload.current_gripper_positions) || {};
  const currentPercent = gripperRadToOpeningPercent(positions[currentGripperJointName()]);
  if (!Number.isFinite(currentPercent)) return false;
  setGripperOpeningValue(currentPercent);
  gripperOpeningSyncedArm = activeArm;
  return true;
}

function syncGripperFromSlider() {
  setGripperOpeningValue(document.getElementById("gripperOpeningInput").value);
}

function syncGripperFromNumber() {
  const input = document.getElementById("gripperOpeningNumber");
  if (input.value === "") return;
  setGripperOpeningValue(input.value);
}

function setGripperInputsDisabled(disabled) {
  document.getElementById("gripperOpeningInput").disabled = disabled;
  document.getElementById("gripperOpeningNumber").disabled = disabled;
}

function queueGripperOpeningSubmit() {
  if (document.getElementById("gripperOpeningNumber").value === "") return;
  const opening = clampPercent(selectedGripperOpening);
  setGripperOpeningValue(opening);
  pendingGripperOpening = opening;
  flushGripperOpeningSubmit();
}

function handleUnlockChange() {
  const unlock = document.getElementById("unlock");
  if (!unlock || !unlock.checked) return;
  const backendSelect = document.getElementById("eefControlBackendSelect");
  const backend = normalizedEefControlBackend(
    (backendSelect && backendSelect.value) || eefControlBackend || (statusPayload && statusPayload.control_backend) || "eef-delta"
  );
  const protection = (statusPayload && statusPayload.collision_protection) || {};
  const eefProtection = protection.eef_jog || protection;
  const eefStrict = backend === "strict-motion-plan";
  const eefPlanner = backend === "planner";
  const eefWithoutCollision =
    !eefStrict &&
    !eefPlanner &&
    (
      backend === "eef-delta" ||
      eefProtection.env_collision === false ||
      eefProtection.self_collision === false
    );
  const presetRestore = (statusPayload && statusPayload.preset_restore_control) || {};
  const presetBackend = presetRestore.configured_backend || "unknown";
  const presetMayBypassPlanner =
    presetBackend === "auto" ||
    presetBackend === "joint-position-service" ||
    presetBackend === "joint-control-request";
  const bodyHeightControl = (statusPayload && statusPayload.body_height_control) || {};
  const bodyHeightBackend = bodyHeightControl.preset_restore_backend || bodyHeightControl.method || "unknown";
  const bodyHeightBypassesPlanner =
    bodyHeightControl.direct_fallback === true ||
    bodyHeightControl.env_collision === false ||
    bodyHeightControl.self_collision === false;
  const bodyShiftControl = (statusPayload && statusPayload.body_shift_control) || {};
  const bodyShiftBackend = bodyShiftControl.preset_restore_backend || bodyShiftControl.method || "unknown";
  const bodyShiftBypassesPlanner =
    bodyShiftControl.direct_fallback === true ||
    bodyShiftControl.env_collision === false ||
    bodyShiftControl.self_collision === false ||
    bodyShiftControl.com_check !== true;
  const waistTurnControl = (statusPayload && statusPayload.waist_turn_control) || {};
  const waistTurnBackend = waistTurnControl.preset_restore_backend || waistTurnControl.method || "unknown";
  const waistTurnBypassesPlanner =
    waistTurnControl.direct_fallback === true ||
    waistTurnControl.env_collision === false ||
    waistTurnControl.self_collision === false ||
    waistTurnControl.com_check !== true;
  if (!eefWithoutCollision && !eefStrict && !presetMayBypassPlanner && !bodyHeightBypassesPlanner && !bodyShiftBypassesPlanner && !waistTurnBypassesPlanner) return;
  const warnings = [];
  if (eefWithoutCollision) {
    warnings.push(`当前 EEF 控制后端为 ${backend}，EEF 运动不带环境避障/自避障。`);
  } else if (eefStrict) {
    warnings.push("当前 EEF 控制后端为笛卡尔线性控制，会在执行后校验非目标轴漂移。");
  }
  if (presetMayBypassPlanner) {
    warnings.push(`当前预设恢复后端为 ${presetBackend}，planner 失败或直接恢复时可能使用不带 planner 避障的关节位置控制。`);
  }
  if (bodyHeightBypassesPlanner) {
    warnings.push(`当前高度控制后端为 ${bodyHeightBackend}，状态显示未启用完整 planner 环境避障/自避障。`);
  }
  if (bodyShiftBypassesPlanner) {
    warnings.push(`当前前后控制后端为 ${bodyShiftBackend}，状态显示未启用完整 planner 环境避障/自避障/COM 检查。`);
  }
  if (waistTurnBypassesPlanner) {
    warnings.push(`当前转动控制后端为 ${waistTurnBackend}，状态显示未启用完整 planner 环境避障/自避障/COM 检查。`);
  }
  window.alert(
    `警示：${warnings.join("\\n")}\\n` +
    "启用运动解锁前，请确认智元精灵 G2 周围空间安全，操作时主动避障。"
  );
}

function fallbackBackupFilename() {
  const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/[.][0-9]{3}Z$/, "Z");
  return `robot_motion_console_backup_${stamp}.json`;
}

function backupFilenameFromDisposition(header) {
  if (!header) return "";
  const match = header.match(/filename="?([^";]+)"?/i);
  return match ? decodeURIComponent(match[1]) : "";
}

async function emergencyStop() {
  if (emergencyStopInFlight) return;
  emergencyStopInFlight = true;
  const button = document.getElementById("emergencyStopButton");
  if (button) button.disabled = true;
  setLastResult({state: "emergency_stop_requested", time: new Date().toISOString()});
  const res = await fetch("/api/emergency-stop", {method: "POST"}).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({
        state: "emergency_stop_network_error",
        error: String(res.networkError),
        note: "the configured service restart may have interrupted the connection after the request was sent",
        time: new Date().toISOString(),
      });
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: "emergency_stop_executed", time: new Date().toISOString()});
  } finally {
    emergencyStopInFlight = false;
    if (button) button.disabled = false;
  }
}

function setRefreshStatusTimerEnabled(enabled) {
  if (refreshStatusTimer !== null) {
    clearInterval(refreshStatusTimer);
    refreshStatusTimer = null;
  }
  if (enabled && !robotCommunicationPaused && !pageHidden()) {
    refreshStatusTimer = setInterval(refreshStatus, STATUS_REFRESH_INTERVAL_MS);
  }
}

function setDiagnosticsStatusTimerEnabled(enabled) {
  if (diagnosticsStatusTimer !== null) {
    clearInterval(diagnosticsStatusTimer);
    diagnosticsStatusTimer = null;
  }
  if (enabled && !robotCommunicationPaused && !pageHidden() && rightPaneView === "diagnostics") {
    diagnosticsStatusTimer = setInterval(refreshDiagnosticsStatus, DIAGNOSTICS_REFRESH_INTERVAL_MS);
  }
}

function syncStatusTimers() {
  const pollingEnabled = !robotCommunicationPaused && !pageHidden();
  setRefreshStatusTimerEnabled(pollingEnabled);
  setDiagnosticsStatusTimerEnabled(pollingEnabled && rightPaneView === "diagnostics");
}

function updateCommunicationPauseButton() {
  const button = document.getElementById("communicationPauseButton");
  if (!button) return;
  button.textContent = robotCommunicationPaused ? "恢复通信" : "暂停通信";
  button.setAttribute("aria-pressed", String(robotCommunicationPaused));
}

function setPausedUiControls(paused) {
  setJogButtonsDisabled(paused);
  for (const feed of Object.keys(videoFeeds)) {
    const config = videoFeeds[feed];
    const button = document.getElementById(config.buttonId);
    if (button) button.disabled = paused;
  }
  updateVideoRecordingStatus(statusPayload && statusPayload.video_recording);
  updateCommunicationPauseButton();
}

async function stopVideoRecordingForPause() {
  const recording = statusPayload && statusPayload.video_recording;
  if (!recording || !recording.active) return null;
  const res = await fetch("/api/video-recording/stop", {method: "POST"}).catch(err => ({ok: false, networkError: err}));
  if (res.networkError) {
    return {state: "pause_recording_stop_failed", error: String(res.networkError)};
  }
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    return {state: "pause_recording_stop_failed", error: payload.detail || payload};
  }
  return {state: "pause_recording_stopped", response: payload};
}

async function pauseRobotCommunication() {
  if (robotCommunicationPaused) return;
  robotCommunicationPaused = true;
  videoFeedEnabledBeforePause = {...videoFeedEnabled};
  setRefreshStatusTimerEnabled(false);
  setDiagnosticsStatusTimerEnabled(false);
  Object.keys(videoFeeds).forEach(feed => setVideoFeedEnabled(feed, false));
  setPausedUiControls(true);
  const recordingStop = await stopVideoRecordingForPause();
  setLastResult({
    state: "robot_communication_paused",
    stopped_status_refresh: true,
    stopped_video_preview: Object.keys(videoFeeds),
    recording_stop: recordingStop,
    time: new Date().toISOString(),
  });
}

async function resumeRobotCommunication() {
  if (!robotCommunicationPaused) return;
  robotCommunicationPaused = false;
  const restoreFeeds = videoFeedEnabledBeforePause || {head: false, left: false, right: false};
  videoFeedEnabledBeforePause = null;
  Object.keys(videoFeeds).forEach(feed => setVideoFeedEnabled(feed, Boolean(restoreFeeds[feed])));
  setPausedUiControls(false);
  await refreshStatus();
  if (rightPaneView === "diagnostics") await refreshDiagnosticsStatus();
  syncStatusTimers();
  setLastResult({state: "robot_communication_resumed", time: new Date().toISOString()});
}

async function toggleRobotCommunicationPause() {
  if (robotCommunicationPaused) {
    await resumeRobotCommunication();
    return;
  }
  await pauseRobotCommunication();
}

async function backupPresets() {
  if (jogInFlight || jointPresetInFlight) return;
  jointPresetInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({state: "exporting_backup", time: new Date().toISOString()});
  const res = await fetch("/api/backup").catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    if (!res.ok) {
      const payload = await res.json().catch(() => ({}));
      setErrorResult(payload);
      return;
    }
    const blob = await res.blob();
    const filename = backupFilenameFromDisposition(res.headers.get("Content-Disposition")) || fallbackBackupFilename();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setLastResult({state: "backup_downloaded", filename, time: new Date().toISOString()});
  } finally {
    jointPresetInFlight = false;
    setJogButtonsDisabled(false);
  }
}

function selectBackupRestoreFile() {
  if (jogInFlight || jointPresetInFlight) return;
  document.getElementById("backupRestoreInput").click();
}

async function restoreBackupFromFile() {
  const input = document.getElementById("backupRestoreInput");
  const file = input.files && input.files[0];
  input.value = "";
  if (!file) return;
  if (jogInFlight || jointPresetInFlight) {
    setLastResult({state: "busy", error: "control request in flight", time: new Date().toISOString()});
    return;
  }
  const ok = window.confirm("恢复备份会追加备份中的自定义姿态，并覆盖本机界面偏好。不会执行机器人运动。继续？");
  if (!ok) return;
  jointPresetInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({state: "restoring_backup", filename: file.name, time: new Date().toISOString()});
  try {
    let payload;
    try {
      payload = JSON.parse(await file.text());
    } catch (err) {
      setLastResult({state: "error", error: `备份文件不是有效 JSON: ${String(err)}`, time: new Date().toISOString()});
      return;
    }
    const res = await fetch("/api/backup/restore", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({payload})
    }).catch(err => ({ok: false, networkError: err}));
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const result = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(result);
      return;
    }
    await loadPreferences();
    await loadJointPresets();
    await refreshStatus();
    setLastResult({...result, state: "backup_restored", source_filename: file.name, time: new Date().toISOString()});
  } finally {
    jointPresetInFlight = false;
    setJogButtonsDisabled(false);
  }
}

function normalizeOptions(values) {
  if (!Array.isArray(values)) return [];
  const seen = [];
  for (const value of values) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric) || numeric <= 0) continue;
    if (seen.find(option => Math.abs(Number(option) - numeric) < 1e-9) !== undefined) continue;
    seen.push(numeric);
    if (seen.length >= maxPresetCount()) break;
  }
  return seen;
}

function normalizeChassisYawOptions(values) {
  if (!Array.isArray(values)) return [];
  const seen = new Set();
  const normalized = [];
  for (const value of values) {
    const yaw = integerDegree(value);
    if (!Number.isFinite(yaw) || yaw <= 0 || seen.has(yaw)) continue;
    seen.add(yaw);
    normalized.push(yaw);
    if (normalized.length >= maxPresetCount()) break;
  }
  return normalized;
}

function applyStepConfig(config) {
  stepConfig = config && typeof config === "object" ? config : null;
}

function requireStepConfig() {
  if (!stepConfig) {
    setLastResult({state: "error", error: "运行时步长配置未加载", time: new Date().toISOString()});
    return null;
  }
  return stepConfig;
}

function maxPresetCount() {
  const count = stepConfig && Number(stepConfig.max_preset_count);
  return Number.isFinite(count) && count > 0 ? count : 0;
}

function stepSpecConfig(name) {
  const config = requireStepConfig();
  if (!config) return null;
  const item = config[name];
  if (!item || typeof item !== "object") {
    setLastResult({state: "error", error: `缺少运行时步长配置: ${name}`, time: new Date().toISOString()});
    return null;
  }
  return item;
}

function stepDefaultOptions(name, normalizer = normalizeOptions) {
  const item = stepSpecConfig(name);
  if (!item) return [];
  return normalizer(item.default_presets);
}

function optionsOrRuntimeDefault(values, name, normalizer = normalizeOptions) {
  const normalized = normalizer(values);
  return normalized.length > 0 ? normalized : stepDefaultOptions(name, normalizer);
}

function stepMax(name) {
  const item = stepSpecConfig(name);
  if (!item) return null;
  return positiveFiniteNumber(item.max);
}

function chassisYawOptionsDegFromPayload(payload) {
  if (Array.isArray(payload.chassis_yaw_presets_deg)) {
    const normalized = normalizeChassisYawOptions(payload.chassis_yaw_presets_deg);
    return normalized.length > 0 ? normalized : stepDefaultOptions("chassis_yaw", normalizeChassisYawOptions);
  }
  if (Array.isArray(payload.chassis_yaw_presets_rad)) {
    const normalized = normalizeChassisYawOptions(payload.chassis_yaw_presets_rad.map(v => Number(v) * 180 / Math.PI));
    return normalized.length > 0 ? normalized : stepDefaultOptions("chassis_yaw", normalizeChassisYawOptions);
  }
  return stepDefaultOptions("chassis_yaw", normalizeChassisYawOptions);
}

function selectedChassisYawDegFromPayload(payload) {
  if (payload.selected_chassis_yaw_deg !== undefined && payload.selected_chassis_yaw_deg !== null) {
    return integerDegree(payload.selected_chassis_yaw_deg);
  }
  if (payload.selected_chassis_yaw_rad !== undefined && payload.selected_chassis_yaw_rad !== null) {
    return integerDegree(Number(payload.selected_chassis_yaw_rad) * 180 / Math.PI);
  }
  return chassisYawOptions[0];
}

function coerceStep(value, options) {
  const numeric = Number(value);
  if (Number.isFinite(numeric) && numeric > 0) {
    const match = options.find(option => Math.abs(Number(option) - numeric) < 1e-9);
    if (match !== undefined) return match;
  }
  return options.length > 0 ? options[0] : null;
}

function positiveFiniteNumber(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) && numeric > 0 ? numeric : null;
}

function populateStepSelect(id, values, selected, unit) {
  const select = document.getElementById(id);
  const current = coerceStep(selected, values);
  select.innerHTML = "";
  for (const value of values) {
    const option = document.createElement("option");
    option.value = numberLabel(value);
    option.textContent = `${numberLabel(value)} ${unit}`;
    option.selected = Math.abs(Number(value) - Number(current)) < 1e-9;
    select.appendChild(option);
  }
  select.value = numberLabel(current);
}

function customStepSpec(kind) {
  const specs = {
    linear: {
      label: "平移步长",
      unit: "mm",
      max: stepMax("linear"),
      options: linearStepOptions,
      selectId: "linearStepSelect",
      set(value, options) { linearStepOptions = options; selectedLinearStep = value; },
    },
    angular: {
      label: "旋转步长",
      unit: "deg",
      max: stepMax("angular"),
      options: angularStepOptions,
      selectId: "angularStepSelect",
      set(value, options) { angularStepOptions = options; selectedAngularStep = value; },
    },
    bodyHeight: {
      label: "高度步长",
      unit: "mm",
      max: stepMax("body_height"),
      options: bodyHeightStepOptions,
      selectId: "bodyHeightStepSelect",
      set(value, options) { bodyHeightStepOptions = options; selectedBodyHeightStep = value; },
    },
    bodyShift: {
      label: "前后步长",
      unit: "mm",
      max: stepMax("body_shift"),
      options: bodyShiftStepOptions,
      selectId: "bodyShiftStepSelect",
      set(value, options) { bodyShiftStepOptions = options; selectedBodyShiftStep = value; },
    },
    waistTurn: {
      label: "转动步长",
      unit: "deg",
      max: stepMax("waist_turn"),
      options: waistTurnStepOptions,
      selectId: "waistTurnStepSelect",
      set(value, options) { waistTurnStepOptions = options; selectedWaistTurnStep = value; },
    },
    chassisDistance: {
      label: "底盘平移步长",
      unit: "m",
      max: stepMax("chassis_distance"),
      options: chassisDistanceOptions,
      selectId: "chassisDistanceStepSelect",
      set(value, options) { chassisDistanceOptions = options; selectedChassisDistance = value; },
    },
    chassisYaw: {
      label: "底盘转向步长",
      unit: "deg",
      max: stepMax("chassis_yaw"),
      integer: true,
      options: chassisYawOptions,
      selectId: "chassisYawStepSelect",
      set(value, options) { chassisYawOptions = options; selectedChassisYaw = value; },
    },
  };
  return specs[kind] || null;
}

async function addCustomStep(kind) {
  if (jogInFlight || jointPresetInFlight) return;
  const spec = customStepSpec(kind);
  if (!spec) return;
  if (!Number.isFinite(spec.max) || spec.max <= 0) {
    setLastResult({state: "error", error: "运行时步长上限未加载", time: new Date().toISOString()});
    return;
  }
  const raw = window.prompt(`${spec.label} (${spec.unit})`);
  if (raw === null) return;
  const value = Number(raw.trim());
  if (!Number.isFinite(value) || value <= 0) {
    setLastResult({state: "error", error: `${spec.label}必须是正数`, time: new Date().toISOString()});
    return;
  }
  if (spec.integer && !Number.isInteger(value)) {
    setLastResult({state: "error", error: `${spec.label}必须是整数 ${spec.unit}`, time: new Date().toISOString()});
    return;
  }
  if (value > spec.max + 1e-9) {
    setLastResult({state: "error", error: `${spec.label}不能超过 ${numberLabel(spec.max)} ${spec.unit}`, time: new Date().toISOString()});
    return;
  }
  let options = spec.options.slice();
  const duplicate = options.find(option => Math.abs(Number(option) - value) < 1e-9);
  if (duplicate !== undefined) {
    spec.set(duplicate, options);
    populateStepSelect(spec.selectId, options, duplicate, spec.unit);
    await saveStepPreferences();
    return;
  }
  const maxCount = maxPresetCount();
  if (!Number.isFinite(maxCount) || maxCount <= 0) {
    setLastResult({state: "error", error: "运行时档位数量上限未加载", time: new Date().toISOString()});
    return;
  }
  if (options.length >= maxCount) {
    setLastResult({state: "error", error: `${spec.label}最多保存 ${maxCount} 个档位`, time: new Date().toISOString()});
    return;
  }
  options.push(value);
  options.sort((a, b) => Number(a) - Number(b));
  spec.set(value, options);
  populateStepSelect(spec.selectId, options, value, spec.unit);
  await saveStepPreferences();
}

async function deleteCurrentStep(kind) {
  if (jogInFlight || jointPresetInFlight) return;
  const spec = customStepSpec(kind);
  if (!spec) return;
  if (spec.options.length <= 1) {
    setLastResult({state: "error", error: `${spec.label}至少保留 1 个档位`, time: new Date().toISOString()});
    return;
  }
  const selected = readStepSelect(spec.selectId, spec.options);
  const index = spec.options.findIndex(option => Math.abs(Number(option) - Number(selected)) < 1e-9);
  if (index < 0) return;
  const options = spec.options.filter((_, optionIndex) => optionIndex !== index);
  const nextIndex = Math.min(index, options.length - 1);
  const nextSelected = options[nextIndex];
  spec.set(nextSelected, options);
  populateStepSelect(spec.selectId, options, nextSelected, spec.unit);
  await saveStepPreferences();
}

function selectedStep(kind) {
  return kind === "linear" ? selectedLinearStep : selectedAngularStep;
}

function normalizedManualJointBackend(value) {
  return ["wireless-joint-position", "legacy-planner"].includes(value)
    ? value
    : "wireless-joint-position";
}

function normalizedEefControlBackend(value) {
  return ["eef-delta", "planner", "strict-motion-plan"].includes(value)
    ? value
    : "eef-delta";
}

function updateEefBackendOptions(options) {
  const select = document.getElementById("eefControlBackendSelect");
  if (!select) return;
  const available = Array.isArray(options) && options.length
    ? new Set(options.map(normalizedEefControlBackend))
    : new Set(["eef-delta", "planner", "strict-motion-plan"]);
  for (const option of select.options) {
    option.disabled = !available.has(option.value);
  }
  if (!available.has(eefControlBackend)) {
    eefControlBackend = available.values().next().value || "eef-delta";
  }
  select.value = eefControlBackend;
}

function setControlMode(mode) {
  const previousMode = controlMode;
  controlMode = ["eef", "joint", "chassis", "height", "bodyShift", "waistTurn"].includes(mode) ? mode : "eef";
  if (controlMode === "height" && previousMode !== "height") {
    window.alert("警示：高度控制只调整躯干下方关节。下降或上升前，请确认双臂、夹爪与底盘之间有足够空间，避免手臂和底盘发生自碰撞。");
  }
  if (controlMode === "bodyShift" && previousMode !== "bodyShift") {
    window.alert("警示：前后控制只调整躯干下方关节，并尽量保持上半身竖直。执行前请确认双臂、夹爪与底盘之间有足够空间，避免自碰撞。");
  }
  if (controlMode === "waistTurn" && previousMode !== "waistTurn") {
    window.alert("警示：转动控制默认只向腰部关节下发目标，不下发双臂目标；兼容规划器链路会把双臂终点保持在转动前位置。执行前请确认双臂、夹爪与底盘之间有足够空间，避免自碰撞。");
  }
  document.getElementById("eefModeButton").classList.toggle("active", controlMode === "eef");
  document.getElementById("jointModeButton").classList.toggle("active", controlMode === "joint");
  document.getElementById("chassisModeButton").classList.toggle("active", controlMode === "chassis");
  document.getElementById("heightModeButton").classList.toggle("active", controlMode === "height");
  document.getElementById("bodyShiftModeButton").classList.toggle("active", controlMode === "bodyShift");
  document.getElementById("waistTurnModeButton").classList.toggle("active", controlMode === "waistTurn");
  for (const node of document.querySelectorAll(".eefModeOnly")) {
    node.classList.toggle("hidden", controlMode !== "eef");
  }
  for (const node of document.querySelectorAll(".jointModeOnly")) {
    node.classList.toggle("hidden", controlMode !== "joint");
  }
  for (const node of document.querySelectorAll(".eefJointModeOnly")) {
    node.classList.toggle("hidden", !["eef", "joint"].includes(controlMode));
  }
  for (const node of document.querySelectorAll(".manualBackendModeOnly")) {
    node.classList.toggle("hidden", !["joint", "height", "bodyShift", "waistTurn"].includes(controlMode));
  }
  for (const node of document.querySelectorAll(".chassisModeOnly")) {
    node.classList.toggle("hidden", controlMode !== "chassis");
  }
  for (const node of document.querySelectorAll(".heightModeOnly")) {
    node.classList.toggle("hidden", controlMode !== "height");
  }
  for (const node of document.querySelectorAll(".bodyShiftModeOnly")) {
    node.classList.toggle("hidden", controlMode !== "bodyShift");
  }
  for (const node of document.querySelectorAll(".waistTurnModeOnly")) {
    node.classList.toggle("hidden", controlMode !== "waistTurn");
  }
  renderJointControls();
  renderChassisControls();
  renderBodyHeightControls();
  renderBodyShiftControls();
  renderWaistTurnControls();
  if (!robotCommunicationPaused) refreshStatus();
}

function setChassisMode(mode) {
  chassisMode = mode === "crab" ? "crab" : "ackermann";
  document.getElementById("ackermannButton").classList.toggle("active", chassisMode === "ackermann");
  document.getElementById("crabButton").classList.toggle("active", chassisMode === "crab");
  renderChassisControls();
}

function toggleJointView() {
  jointView = jointView === "torso" ? "arms" : "torso";
  renderJointControls();
}

function displayNameForPreset(preset) {
  return presetDisplayNames[preset.name] || preset.label || preset.name;
}

function jointPresetRestoreWarning(preset) {
  const name = displayNameForPreset(preset);
  const lines = [
    `恢复上半身预设：${name}`,
    `内部名称：${preset.name}`,
    "",
    "该操作会恢复上半身预设姿态，并包含头部目标。",
    "恢复过程中可能产生躯干、双臂和头部运动。",
    "执行前必须确认智元精灵 G2 周围空间安全，双臂不会碰撞底盘或外部物体。",
  ];
  lines.push("", "继续执行该姿态恢复？");
  return lines.join("\\n");
}

function isSavedPreset(preset) {
  return typeof preset.name === "string" && preset.name.startsWith("saved_pose.");
}

function readStepSelect(id, options) {
  return coerceStep(document.getElementById(id).value, options);
}

function normalizedChassisWheelAlignDelay(value) {
  const delay = Number(value);
  if (!Number.isFinite(delay) || delay < 0 || delay > 2) return 0;
  return delay;
}

function readChassisWheelAlignDelay() {
  const input = document.getElementById("chassisWheelAlignDelayInput");
  return normalizedChassisWheelAlignDelay(input ? input.value : selectedChassisWheelAlignDelay);
}

function bodyShiftMaxHeightDriftLimit() {
  const control = statusPayload && statusPayload.body_shift_control;
  const limit = Number(control && control.max_height_drift_limit_m);
  return Number.isFinite(limit) && limit >= 0 ? limit : 1;
}

function normalizedBodyShiftMaxHeightDrift(value) {
  const drift = Number(value);
  const limit = bodyShiftMaxHeightDriftLimit();
  if (!Number.isFinite(drift) || drift < 0) return 0.08;
  return Math.min(drift, limit);
}

function readBodyShiftMaxHeightDrift() {
  const input = document.getElementById("bodyShiftMaxHeightDriftInput");
  return normalizedBodyShiftMaxHeightDrift(input ? input.value : selectedBodyShiftMaxHeightDrift);
}

function updateBodyShiftMaxHeightDriftInput() {
  const input = document.getElementById("bodyShiftMaxHeightDriftInput");
  if (!input) return;
  const limit = bodyShiftMaxHeightDriftLimit();
  input.max = String(limit);
  const current = Number(input.value);
  if (Number.isFinite(current) && current > limit) {
    selectedBodyShiftMaxHeightDrift = limit;
    input.value = String(limit);
  }
}

function applyPreferences(payload) {
  if (!requireStepConfig()) return;
  activeArm = payload.active_arm || activeArm;
  linearStepOptions = optionsOrRuntimeDefault(payload.linear_presets_mm, "linear");
  angularStepOptions = optionsOrRuntimeDefault(payload.angular_presets_deg, "angular");
  bodyHeightStepOptions = optionsOrRuntimeDefault(payload.body_height_presets_mm, "body_height");
  bodyShiftStepOptions = optionsOrRuntimeDefault(payload.body_shift_presets_mm, "body_shift");
  waistTurnStepOptions = optionsOrRuntimeDefault(payload.waist_turn_presets_deg, "waist_turn");
  chassisDistanceOptions = optionsOrRuntimeDefault(payload.chassis_distance_presets_m, "chassis_distance");
  chassisYawOptions = chassisYawOptionsDegFromPayload(payload);
  selectedLinearStep = coerceStep(payload.selected_linear_step_mm, linearStepOptions);
  selectedAngularStep = coerceStep(payload.selected_angular_step_deg, angularStepOptions);
  selectedBodyHeightStep = coerceStep(payload.selected_body_height_step_mm, bodyHeightStepOptions);
  selectedBodyShiftStep = coerceStep(payload.selected_body_shift_step_mm, bodyShiftStepOptions);
  selectedWaistTurnStep = coerceStep(payload.selected_waist_turn_step_deg, waistTurnStepOptions);
  selectedChassisDistance = coerceStep(payload.selected_chassis_distance_m, chassisDistanceOptions);
  selectedChassisYaw = coerceStep(selectedChassisYawDegFromPayload(payload), chassisYawOptions);
  selectedChassisWheelAlignDelay = normalizedChassisWheelAlignDelay(payload.chassis_wheel_align_delay_s);
  selectedBodyShiftMaxHeightDrift = normalizedBodyShiftMaxHeightDrift(payload.body_shift_max_height_drift_m);
  manualJointBackend = normalizedManualJointBackend(payload.manual_joint_backend);
  eefControlBackend = normalizedEefControlBackend(payload.eef_control_backend);
  preferencesLoaded = true;
  populateStepSelect("linearStepSelect", linearStepOptions, selectedLinearStep, "mm");
  populateStepSelect("angularStepSelect", angularStepOptions, selectedAngularStep, "deg");
  populateStepSelect("bodyHeightStepSelect", bodyHeightStepOptions, selectedBodyHeightStep, "mm");
  populateStepSelect("bodyShiftStepSelect", bodyShiftStepOptions, selectedBodyShiftStep, "mm");
  populateStepSelect("waistTurnStepSelect", waistTurnStepOptions, selectedWaistTurnStep, "deg");
  populateStepSelect("chassisDistanceStepSelect", chassisDistanceOptions, selectedChassisDistance, "m");
  populateStepSelect("chassisYawStepSelect", chassisYawOptions, selectedChassisYaw, "deg");
  const chassisWheelAlignDelayInput = document.getElementById("chassisWheelAlignDelayInput");
  if (chassisWheelAlignDelayInput) chassisWheelAlignDelayInput.value = String(selectedChassisWheelAlignDelay);
  const bodyShiftMaxHeightDriftInput = document.getElementById("bodyShiftMaxHeightDriftInput");
  if (bodyShiftMaxHeightDriftInput) {
    bodyShiftMaxHeightDriftInput.max = String(bodyShiftMaxHeightDriftLimit());
    bodyShiftMaxHeightDriftInput.value = String(selectedBodyShiftMaxHeightDrift);
  }
  updateBodyShiftMaxHeightDriftInput();
  const backendSelect = document.getElementById("manualJointBackendSelect");
  if (backendSelect) backendSelect.value = manualJointBackend;
  updateEefBackendOptions(statusPayload && statusPayload.eef_control_backend_options);
  renderAxes();
  renderJointControls();
  renderBodyHeightControls();
  renderBodyShiftControls();
  renderWaistTurnControls();
  renderChassisControls();
}

function renderAxes() {
  const root = document.getElementById("axes");
  root.innerHTML = "";
  for (const [axis, title, sub, unit, stepKind] of axisDefs) {
    const value = selectedStep(stepKind);
    const panel = document.createElement("div");
    panel.className = "axis";
    panel.innerHTML = `
      <div class="axisHead">
        <div class="axisTitle">${title}</div>
        <div class="axisSub">${sub}</div>
      </div>
      <div class="buttons"></div>
    `;
    const buttons = panel.querySelector(".buttons");
    const neg = document.createElement("button");
    neg.className = "neg";
    neg.textContent = `-${numberLabel(value)}${unit}`;
    neg.onclick = () => jog(axis, -value, unit);
    neg.dataset.jogButton = "true";
    buttons.appendChild(neg);
    const pos = document.createElement("button");
    pos.className = "pos";
    pos.textContent = `+${numberLabel(value)}${unit}`;
    pos.onclick = () => jog(axis, value, unit);
    pos.dataset.jogButton = "true";
    buttons.appendChild(pos);
    root.appendChild(panel);
  }
}

function renderJointControls() {
  const root = document.getElementById("jointControls");
  if (!root) return;
  root.innerHTML = "";
  const step = selectedAngularStep;
  document.getElementById("jointViewTitle").textContent = jointView === "torso" ? "躯干关节" : "手臂关节";
  document.getElementById("jointViewToggle").textContent = jointView === "torso" ? "切换到手臂" : "切换到躯干";
  const current = (statusPayload && statusPayload.current_joint_positions) || {};
  for (const [groupTitle, joints] of jointGroups[jointView]) {
    const group = document.createElement("div");
    group.className = "jointGroup";
    const title = document.createElement("div");
    title.className = "jointGroupTitle";
    title.textContent = groupTitle;
    group.appendChild(title);
    const rows = document.createElement("div");
    rows.className = "jointRows";
    for (const [jointName, label] of joints) {
      const row = document.createElement("div");
      row.className = "jointRow";
      const name = document.createElement("div");
      name.className = "jointName";
      name.title = jointName;
      name.textContent = label;
      const value = document.createElement("div");
      value.className = "jointValue";
      value.textContent = degreeLabelFromRad(current[jointName]);
      const neg = document.createElement("button");
      neg.className = "neg";
      neg.textContent = `-${numberLabel(step)}°`;
      neg.onclick = () => jointJog(jointName, -step);
      neg.dataset.jointButton = "true";
      neg.disabled = jogInFlight || jointPresetInFlight;
      const pos = document.createElement("button");
      pos.className = "pos";
      pos.textContent = `+${numberLabel(step)}°`;
      pos.onclick = () => jointJog(jointName, step);
      pos.dataset.jointButton = "true";
      pos.disabled = jogInFlight || jointPresetInFlight;
      row.appendChild(name);
      row.appendChild(value);
      row.appendChild(neg);
      row.appendChild(pos);
      rows.appendChild(row);
    }
    group.appendChild(rows);
    root.appendChild(group);
  }
}

function renderChassisControls() {
  const root = document.getElementById("chassisControls");
  if (!root) return;
  root.innerHTML = "";
  for (const [axis, title, stepKind, unit, controls] of chassisDefs[chassisMode]) {
    const step = stepKind === "yaw" ? selectedChassisYaw : selectedChassisDistance;
    const panel = document.createElement("div");
    panel.className = "chassisAxis";
    const heading = document.createElement("div");
    heading.className = "chassisAxisTitle";
    heading.textContent = title;
    panel.appendChild(heading);
    const buttons = document.createElement("div");
    buttons.className = "buttons";
    for (const [label, direction] of controls) {
      const value = direction * step;
      const button = document.createElement("button");
      button.className = direction < 0 ? "neg" : "pos";
      button.textContent = `${label} ${direction < 0 ? "-" : "+"}${numberLabel(step)} ${unit}`;
      button.onclick = () => chassisJog(axis, value, unit);
      button.dataset.chassisButton = "true";
      button.disabled = jogInFlight || jointPresetInFlight;
      buttons.appendChild(button);
    }
    panel.appendChild(buttons);
    root.appendChild(panel);
  }
}

function renderBodyHeightControls() {
  if (!preferencesLoaded) return;
  const downButton = document.getElementById("bodyHeightDownButton");
  const upButton = document.getElementById("bodyHeightUpButton");
  if (!downButton || !upButton) return;
  downButton.textContent = `下降 -${numberLabel(selectedBodyHeightStep)} mm`;
  upButton.textContent = `上升 +${numberLabel(selectedBodyHeightStep)} mm`;
  const heightStatus = statusPayload && statusPayload.body_height;
  const available = Boolean(heightStatus && heightStatus.available);
  const curveState = heightStatus && heightStatus.curve_state;
  const onCurve = Boolean(curveState && curveState.on_curve);
  const disabled = jogInFlight || jointPresetInFlight || !available || !onCurve;
  downButton.disabled = disabled;
  upButton.disabled = disabled;
}

function renderBodyShiftControls() {
  if (!preferencesLoaded) return;
  const backwardButton = document.getElementById("bodyShiftBackwardButton");
  const forwardButton = document.getElementById("bodyShiftForwardButton");
  if (!backwardButton || !forwardButton) return;
  backwardButton.textContent = `后移 -${numberLabel(selectedBodyShiftStep)} mm`;
  forwardButton.textContent = `前移 +${numberLabel(selectedBodyShiftStep)} mm`;
  const shiftStatus = statusPayload && statusPayload.body_shift;
  const available = Boolean(shiftStatus && shiftStatus.available);
  const upright = Boolean(shiftStatus && shiftStatus.upright);
  const disabled = jogInFlight || jointPresetInFlight || !available || !upright;
  backwardButton.disabled = disabled;
  forwardButton.disabled = disabled;
}

function renderWaistTurnControls() {
  if (!preferencesLoaded) return;
  const rightButton = document.getElementById("waistTurnRightButton");
  const leftButton = document.getElementById("waistTurnLeftButton");
  if (!rightButton || !leftButton) return;
  rightButton.textContent = `右转 -${numberLabel(selectedWaistTurnStep)}°`;
  leftButton.textContent = `左转 +${numberLabel(selectedWaistTurnStep)}°`;
  const turnStatus = statusPayload && statusPayload.waist_turn;
  const available = Boolean(turnStatus && turnStatus.available);
  const disabled = jogInFlight || jointPresetInFlight || !available;
  rightButton.disabled = disabled;
  leftButton.disabled = disabled;
}

async function setArm(arm) {
  const res = await fetch("/api/arm", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({arm})
  });
  if (!res.ok) {
    setStatus({error: await res.text()});
    return;
  }
  activeArm = arm;
  document.getElementById("leftArm").classList.toggle("active", arm === "left");
  document.getElementById("rightArm").classList.toggle("active", arm === "right");
  refreshStatus();
}

async function loadPreferences() {
  const res = await fetch("/api/preferences");
  if (!res.ok) return;
  const payload = await res.json();
  applyPreferences(payload);
}

async function loadJointPresets() {
  const res = await fetch("/api/joint-presets");
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    document.getElementById("jointPresetDetail").textContent = JSON.stringify({error: payload.detail || payload}, null, 2);
    return;
  }
  const byName = new Map((payload.presets || []).map(preset => [preset.name, preset]));
  const savedPresets = (payload.presets || []).filter(isSavedPreset);
  jointPresets = presetOrder.map(name => byName.get(name)).filter(Boolean).concat(savedPresets);
  const select = document.getElementById("jointPresetSelect");
  select.innerHTML = "";
  if (jointPresets.length === 0) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "无可用预设";
    option.disabled = true;
    option.selected = true;
    select.appendChild(option);
  }
  for (const preset of jointPresets) {
    const option = document.createElement("option");
    option.value = preset.name;
    option.textContent = displayNameForPreset(preset);
    select.appendChild(option);
  }
  renderJointPresetDetail();
}

function selectedJointPreset() {
  const name = document.getElementById("jointPresetSelect").value;
  return jointPresets.find(preset => preset.name === name) || null;
}

function updateJointPresetActionButtons() {
  const deleteButton = document.getElementById("deletePresetButton");
  if (!deleteButton) return;
  deleteButton.disabled = jointPresetInFlight || jogInFlight || !isSavedPreset(selectedJointPreset());
}

function renderJointPresetDetail() {
  const preset = selectedJointPreset();
  const detail = preset
    ? {...preset, display_name: displayNameForPreset(preset)}
    : {message: "no matching presets", expected: presetOrder};
  document.getElementById("jointPresetDetail").textContent = JSON.stringify(detail, null, 2);
  updateJointPresetActionButtons();
}

async function saveStepPreferences() {
  selectedLinearStep = readStepSelect("linearStepSelect", linearStepOptions);
  selectedAngularStep = readStepSelect("angularStepSelect", angularStepOptions);
  selectedBodyHeightStep = readStepSelect("bodyHeightStepSelect", bodyHeightStepOptions);
  selectedBodyShiftStep = readStepSelect("bodyShiftStepSelect", bodyShiftStepOptions);
  selectedWaistTurnStep = readStepSelect("waistTurnStepSelect", waistTurnStepOptions);
  selectedChassisDistance = readStepSelect("chassisDistanceStepSelect", chassisDistanceOptions);
  selectedChassisYaw = readStepSelect("chassisYawStepSelect", chassisYawOptions);
  selectedChassisWheelAlignDelay = readChassisWheelAlignDelay();
  selectedBodyShiftMaxHeightDrift = readBodyShiftMaxHeightDrift();
  manualJointBackend = normalizedManualJointBackend(document.getElementById("manualJointBackendSelect")?.value);
  eefControlBackend = normalizedEefControlBackend(document.getElementById("eefControlBackendSelect")?.value);
  renderAxes();
  renderBodyHeightControls();
  renderBodyShiftControls();
  renderWaistTurnControls();
  renderChassisControls();
  const body = {
    active_arm: activeArm,
    linear_presets_mm: linearStepOptions,
    angular_presets_deg: angularStepOptions,
    body_height_presets_mm: bodyHeightStepOptions,
    body_shift_presets_mm: bodyShiftStepOptions,
    waist_turn_presets_deg: waistTurnStepOptions,
    chassis_distance_presets_m: chassisDistanceOptions,
    chassis_yaw_presets_deg: chassisYawOptions,
    selected_linear_step_mm: selectedLinearStep,
    selected_angular_step_deg: selectedAngularStep,
    selected_body_height_step_mm: selectedBodyHeightStep,
    selected_body_shift_step_mm: selectedBodyShiftStep,
    selected_waist_turn_step_deg: selectedWaistTurnStep,
    selected_chassis_distance_m: selectedChassisDistance,
    selected_chassis_yaw_deg: selectedChassisYaw,
    manual_joint_backend: manualJointBackend,
    eef_control_backend: eefControlBackend,
    chassis_wheel_align_delay_s: selectedChassisWheelAlignDelay,
    body_shift_max_height_drift_m: selectedBodyShiftMaxHeightDrift
  };
  const res = await fetch("/api/preferences", {
    method: "PUT",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body)
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    setStatus({error: payload.detail || payload});
    return;
  }
  applyPreferences(payload);
  setStatus(payload);
}

async function chassisJog(axis, value, unit) {
  if (jogInFlight || jointPresetInFlight) return;
  jogInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({
    state: "sending_chassis_jog",
    mode: chassisMode,
    axis,
    value,
    unit,
    ui_unlock: document.getElementById("unlock").checked,
    time: new Date().toISOString()
  });
  const res = await fetch("/api/chassis-jog", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      mode: chassisMode,
      axis,
      value,
      unit,
      confirm_motion: document.getElementById("unlock").checked
    })
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: payload.executed ? "executed_chassis_jog" : "dry_run_chassis_jog", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jogInFlight = false;
    setJogButtonsDisabled(false);
  }
}

async function bodyHeightJog(value, allowUnsafeFallback = false) {
  if (jogInFlight || jointPresetInFlight) return;
  jogInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({
    state: "sending_body_height_jog",
    value,
    unit: "mm",
    ui_unlock: document.getElementById("unlock").checked,
    time: new Date().toISOString()
  });
  const res = await fetch("/api/body-height-jog", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      value,
      unit: "mm",
      backend: manualJointBackend,
      confirm_motion: document.getElementById("unlock").checked,
      allow_unsafe_fallback: Boolean(allowUnsafeFallback)
    })
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      const fallbackDecision = confirmUnsafeFallback(payload);
      if (fallbackDecision === "confirmed") {
        jogInFlight = false;
        setJogButtonsDisabled(false);
        await bodyHeightJog(value, true);
        return;
      }
      if (fallbackDecision === "cancelled") return;
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: payload.executed ? "executed_body_height_jog" : "dry_run_body_height_jog", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jogInFlight = false;
    setJogButtonsDisabled(false);
  }
}

async function bodyShiftJog(value, allowUnsafeFallback = false) {
  if (jogInFlight || jointPresetInFlight) return;
  jogInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({
    state: "sending_body_shift_jog",
    value,
    unit: "mm",
    ui_unlock: document.getElementById("unlock").checked,
    time: new Date().toISOString()
  });
  const res = await fetch("/api/body-shift-jog", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      value,
      unit: "mm",
      backend: manualJointBackend,
      max_height_drift_m: readBodyShiftMaxHeightDrift(),
      confirm_motion: document.getElementById("unlock").checked,
      allow_unsafe_fallback: Boolean(allowUnsafeFallback)
    })
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      const fallbackDecision = confirmUnsafeFallback(payload);
      if (fallbackDecision === "confirmed") {
        jogInFlight = false;
        setJogButtonsDisabled(false);
        await bodyShiftJog(value, true);
        return;
      }
      if (fallbackDecision === "cancelled") return;
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: payload.executed ? "executed_body_shift_jog" : "dry_run_body_shift_jog", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jogInFlight = false;
    setJogButtonsDisabled(false);
  }
}

async function waistTurnJog(value, allowUnsafeFallback = false) {
  if (jogInFlight || jointPresetInFlight) return;
  jogInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({
    state: "sending_waist_turn_jog",
    value,
    unit: "deg",
    ui_unlock: document.getElementById("unlock").checked,
    time: new Date().toISOString()
  });
  const res = await fetch("/api/waist-turn-jog", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      value,
      unit: "deg",
      backend: manualJointBackend,
      confirm_motion: document.getElementById("unlock").checked,
      allow_unsafe_fallback: Boolean(allowUnsafeFallback)
    })
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      const fallbackDecision = confirmUnsafeFallback(payload);
      if (fallbackDecision === "confirmed") {
        jogInFlight = false;
        setJogButtonsDisabled(false);
        await waistTurnJog(value, true);
        return;
      }
      if (fallbackDecision === "cancelled") return;
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: payload.executed ? "executed_waist_turn_jog" : "dry_run_waist_turn_jog", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jogInFlight = false;
    setJogButtonsDisabled(false);
  }
}

async function jog(axis, value, unit) {
  if (jogInFlight || jointPresetInFlight) return;
  jogInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({
    state: "sending",
    arm: activeArm,
    axis,
    value,
    unit,
    ui_unlock: document.getElementById("unlock").checked,
    time: new Date().toISOString()
  });
  const res = await fetch("/api/jog", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      arm: activeArm,
      axis,
      value,
      unit,
      confirm_motion: document.getElementById("unlock").checked
    })
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: payload.executed ? "executed" : "dry_run", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jogInFlight = false;
    setJogButtonsDisabled(false);
  }
}

async function jointJog(jointName, value, allowUnsafeFallback = false) {
  if (jogInFlight || jointPresetInFlight) return;
  jogInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({
    state: "sending_joint_jog",
    joint_name: jointName,
    value,
    unit: "deg",
    ui_unlock: document.getElementById("unlock").checked,
    time: new Date().toISOString()
  });
  const res = await fetch("/api/joint-jog", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      joint_name: jointName,
      value,
      unit: "deg",
      backend: manualJointBackend,
      confirm_motion: document.getElementById("unlock").checked,
      allow_unsafe_fallback: Boolean(allowUnsafeFallback)
    })
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      const fallbackDecision = confirmUnsafeFallback(payload);
      if (fallbackDecision === "confirmed") {
        jogInFlight = false;
        setJogButtonsDisabled(false);
        await jointJog(jointName, value, true);
        return;
      }
      if (fallbackDecision === "cancelled") return;
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: payload.executed ? "executed_joint_jog" : "dry_run_joint_jog", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jogInFlight = false;
    setJogButtonsDisabled(false);
  }
}

async function flushGripperOpeningSubmit() {
  if (gripperInFlight) return;
  if (jogInFlight || jointPresetInFlight) {
    window.setTimeout(flushGripperOpeningSubmit, 100);
    return;
  }
  const opening = pendingGripperOpening;
  pendingGripperOpening = null;
  if (opening === null) return;
  setGripperOpeningValue(opening);
  gripperInFlight = true;
  jogInFlight = true;
  setGripperInputsDisabled(true);
  setJogButtonsDisabled(true);
  setLastResult({
    state: "sending_gripper_auto",
    arm: activeArm,
    opening_percent: opening,
    target_position_rad: openingPercentToGripperRad(opening),
    ui_unlock: document.getElementById("unlock").checked,
    confirm_motion: document.getElementById("unlock").checked,
    time: new Date().toISOString()
  });
  const res = await fetch("/api/gripper", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      arm: activeArm,
      opening_percent: opening,
      confirm_motion: document.getElementById("unlock").checked
    })
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: payload.executed ? "executed_gripper_auto" : "dry_run_gripper_auto", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    gripperInFlight = false;
    jogInFlight = false;
    setGripperInputsDisabled(false);
    setJogButtonsDisabled(false);
    if (pendingGripperOpening !== null) {
      flushGripperOpeningSubmit();
    }
  }
}

async function restoreJointPreset(confirmMotion, allowUnsafeFallback = false) {
  if (jogInFlight || jointPresetInFlight) return;
  const preset = selectedJointPreset();
  if (!preset) {
    setLastResult({state: "error", error: "no joint preset selected", time: new Date().toISOString()});
    return;
  }
  const unlockChecked = document.getElementById("unlock").checked;
  if (confirmMotion && !allowUnsafeFallback && !window.confirm(jointPresetRestoreWarning(preset))) {
    setLastResult({
      state: "cancelled_joint_preset_restore",
      preset_name: preset.name,
      preset_display_name: displayNameForPreset(preset),
      time: new Date().toISOString()
    });
    return;
  }
  jointPresetInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({
    state: "sending_joint_preset",
    preset_name: preset.name,
    ui_unlock: unlockChecked,
    confirm_motion: Boolean(confirmMotion),
    allow_unsafe_fallback: Boolean(allowUnsafeFallback),
    include_head: true,
    time: new Date().toISOString()
  });
  const res = await fetch("/api/joint-presets/restore", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      preset_name: preset.name,
      confirm_motion: Boolean(confirmMotion && unlockChecked),
      include_head: true,
      allow_unsafe_fallback: Boolean(allowUnsafeFallback)
    })
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      const fallbackDecision = confirmUnsafeFallback(payload);
      if (fallbackDecision === "confirmed") {
        jointPresetInFlight = false;
        setJogButtonsDisabled(false);
        await restoreJointPreset(confirmMotion, true);
        return;
      }
      if (fallbackDecision === "cancelled") return;
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: payload.executed ? "executed_joint_preset" : "dry_run_joint_preset", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jointPresetInFlight = false;
    setJogButtonsDisabled(false);
  }
}

async function saveCurrentJointPreset() {
  if (jogInFlight || jointPresetInFlight) return;
  const rawName = window.prompt("请输入姿态名称");
  if (rawName === null) return;
  const label = rawName.trim();
  if (!label) {
    setLastResult({state: "error", error: "姿态名称不能为空", time: new Date().toISOString()});
    return;
  }
  jointPresetInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({state: "saving_joint_preset", label, time: new Date().toISOString()});
  const res = await fetch("/api/joint-presets/save", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({label})
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(payload);
      return;
    }
    await loadJointPresets();
    const select = document.getElementById("jointPresetSelect");
    select.value = payload.preset_name;
    renderJointPresetDetail();
    setLastResult({...payload, state: "saved_joint_preset", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jointPresetInFlight = false;
    setJogButtonsDisabled(false);
  }
}

async function deleteSelectedJointPreset() {
  if (jogInFlight || jointPresetInFlight) return;
  const preset = selectedJointPreset();
  if (!preset || !isSavedPreset(preset)) {
    setLastResult({state: "error", error: "只能删除自定义保存的姿态", time: new Date().toISOString()});
    return;
  }
  if (!window.confirm(`删除姿态：${displayNameForPreset(preset)}？`)) return;
  jointPresetInFlight = true;
  setJogButtonsDisabled(true);
  setLastResult({state: "deleting_joint_preset", preset_name: preset.name, time: new Date().toISOString()});
  const res = await fetch(`/api/joint-presets/${encodeURIComponent(preset.name)}`, {
    method: "DELETE"
  }).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(payload);
      return;
    }
    await loadJointPresets();
    setLastResult({...payload, state: "deleted_joint_preset", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    jointPresetInFlight = false;
    setJogButtonsDisabled(false);
    updateJointPresetActionButtons();
  }
}

function visibleStatusSections() {
  const sections = new Set([
    "base",
    "battery",
    "video_recording",
    "physical_estop",
  ]);
  if (controlMode === "eef") {
    sections.add("eef_pose");
    sections.add("gripper");
  } else if (controlMode === "joint") {
    sections.add("joints");
  } else if (controlMode === "height") {
    sections.add("joints");
    sections.add("body_height");
  } else if (controlMode === "bodyShift") {
    sections.add("joints");
    sections.add("body_shift");
  } else if (controlMode === "waistTurn") {
    sections.add("joints");
    sections.add("waist_turn");
  }
  return Array.from(sections);
}

async function refreshStatus() {
  if (robotCommunicationPaused || pageHidden()) return;
  const sections = visibleStatusSections();
  const res = await fetch(`/api/status?sections=${encodeURIComponent(sections.join(","))}`);
  const payload = await res.json();
  statusPayload = {...(statusPayload || {}), ...payload};
  const merged = statusPayload;
  if ("robot_sn" in payload) updateConsoleTitle(payload.robot_sn);
  if ("battery_status" in payload) updateBatteryStatus(payload.battery_status);
  if ("physical_estop_status" in payload) updatePhysicalEstopStatus(payload.physical_estop_status);
  if ("step_config" in payload) applyStepConfig(payload.step_config);
  updateBodyShiftMaxHeightDriftInput();
  if (payload.preferences && payload.preferences.eef_control_backend) {
    eefControlBackend = normalizedEefControlBackend(payload.preferences.eef_control_backend);
  }
  if ("eef_control_backend_options" in payload) updateEefBackendOptions(payload.eef_control_backend_options);
  if ("active_arm" in payload) {
    activeArm = payload.active_arm || activeArm;
    document.getElementById("leftArm").classList.toggle("active", activeArm === "left");
    document.getElementById("rightArm").classList.toggle("active", activeArm === "right");
  }
  if ("camera_feeds" in payload) {
    const feeds = payload.camera_feeds || {};
    updateCameraLabel("head", feeds.head);
    updateCameraLabel("left", feeds.left);
    updateCameraLabel("right", feeds.right);
  }
  if ("video_recording" in payload) updateVideoRecordingStatus(payload.video_recording);
  if ("current_pose" in payload || "healthy" in payload || "error" in payload) updateEefPosition(merged);
  if ("current_gripper_positions" in payload || "gripper_position_error" in payload) {
    syncGripperOpeningFromStatus(merged);
    updateGripperStatus(merged);
  }
  if ("body_height" in payload) updateBodyHeightStatus(payload.body_height);
  if ("body_shift" in payload) updateBodyShiftStatus(payload.body_shift);
  if ("waist_turn" in payload) updateWaistTurnStatus(payload.waist_turn);
  if ("diagnostics" in payload) updateDiagnostics(payload.diagnostics);
  if (preferencesLoaded) {
    renderJointControls();
    renderChassisControls();
    renderBodyHeightControls();
    renderBodyShiftControls();
    renderWaistTurnControls();
  }
  setStatus(merged);
}

async function refreshDiagnosticsStatus() {
  if (robotCommunicationPaused || pageHidden() || rightPaneView !== "diagnostics") return;
  const res = await fetch("/api/status?sections=diagnostics");
  const payload = await res.json();
  statusPayload = {...(statusPayload || {}), ...payload};
  if ("diagnostics" in payload) updateDiagnostics(payload.diagnostics);
  setStatus(statusPayload);
}

function setRightPaneView(view) {
  const nextView = view === "diagnostics" ? "diagnostics" : "video";
  if (rightPaneView !== "diagnostics" && nextView === "diagnostics") {
    videoFeedEnabledBeforeDiagnostics = {...videoFeedEnabled};
    Object.keys(videoFeeds).forEach(feed => setVideoFeedEnabled(feed, false));
  } else if (rightPaneView === "diagnostics" && nextView === "video") {
    const restoreFeeds = videoFeedEnabledBeforeDiagnostics || {head: false, left: false, right: false};
    videoFeedEnabledBeforeDiagnostics = null;
    if (!robotCommunicationPaused) {
      Object.keys(videoFeeds).forEach(feed => setVideoFeedEnabled(feed, Boolean(restoreFeeds[feed])));
    }
  }
  rightPaneView = nextView;
  const videoView = document.getElementById("videoPreviewView");
  const diagnosticsView = document.getElementById("diagnosticsView");
  if (videoView) videoView.classList.toggle("hidden", rightPaneView !== "video");
  if (diagnosticsView) diagnosticsView.classList.toggle("hidden", rightPaneView !== "diagnostics");
  const videoButton = document.getElementById("videoViewButton");
  const diagnosticsButton = document.getElementById("diagnosticsViewButton");
  if (videoButton) {
    videoButton.classList.toggle("active", rightPaneView === "video");
    videoButton.setAttribute("aria-selected", String(rightPaneView === "video"));
  }
  if (diagnosticsButton) {
    diagnosticsButton.classList.toggle("active", rightPaneView === "diagnostics");
    diagnosticsButton.setAttribute("aria-selected", String(rightPaneView === "diagnostics"));
  }
  syncStatusTimers();
  if (!robotCommunicationPaused && !pageHidden()) {
    refreshStatus();
    if (rightPaneView === "diagnostics") refreshDiagnosticsStatus();
  }
}

function updateDiagnostics(diagnostics) {
  const summary = diagnostics && diagnostics.summary ? diagnostics.summary : {};
  const severity = summary.severity || "warning";
  const severityNode = document.getElementById("diagnosticsSeverity");
  if (severityNode) {
    severityNode.className = `diagnosticSeverity ${severity}`;
    severityNode.textContent = diagnosticSeverityText(severity);
  }
  setText("diagnosticsUpdatedAt", summary.updated_at ? `更新时间 ${formatDiagnosticTime(summary.updated_at)}` : "--");
  setText(
    "diagnosticsCounts",
    `错误 ${Number(summary.error_count || 0)} / 警告 ${Number(summary.warning_count || 0)}`
  );
  renderDiagnosticIssues(diagnostics && diagnostics.issues);
  renderPhysicalEstopDiagnostics(diagnostics && diagnostics.physical_estop);
  renderWholeBodyDiagnostics(diagnostics && diagnostics.whole_body);
  renderJointDiagnostics(
    "diagnosticUpperBody",
    "diagnosticUpperBodyStatus",
    diagnostics && diagnostics.upper_body_joints
  );
  renderJointDiagnostics(
    "diagnosticChassisJoints",
    "diagnosticChassisJointStatus",
    diagnostics && diagnostics.chassis_joints
  );
  renderChassisPowerDiagnostics(diagnostics && diagnostics.chassis_power);
  renderPncTaskDiagnostics(diagnostics && diagnostics.pnc_task);
}

function diagnosticSeverityText(severity) {
  if (severity === "ok") return "未发现异常";
  if (severity === "error") return "存在错误";
  return "存在警告";
}

function formatDiagnosticTime(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleTimeString();
}

function setText(id, value) {
  const node = document.getElementById(id);
  if (node) node.textContent = value;
}

function clearNode(node) {
  if (!node) return;
  while (node.firstChild) node.removeChild(node.firstChild);
}

function renderDiagnosticIssues(rawIssues) {
  const root = document.getElementById("diagnosticIssues");
  if (!root) return;
  clearNode(root);
  const issues = Array.isArray(rawIssues) ? rawIssues : [];
  setText("diagnosticIssueCount", `${issues.length} 项`);
  if (!issues.length) {
    const empty = document.createElement("div");
    empty.className = "diagnosticMuted";
    empty.textContent = "当前没有诊断异常。";
    root.appendChild(empty);
    return;
  }
  const header = document.createElement("div");
  header.className = "diagnosticIssue diagnosticIssueHeader";
  for (const value of ["级别", "分组", "问题", "含义", "值"]) {
    const cell = document.createElement("span");
    cell.textContent = value;
    header.appendChild(cell);
  }
  root.appendChild(header);
  for (const issue of issues) {
    const row = document.createElement("div");
    const severity = String(issue.severity || "warning");
    row.className = `diagnosticIssue ${severity}`;
    for (const value of [
      severity === "error" ? "错误" : "警告",
      issue.group || "--",
      issue.message || issue.code || "--",
      issue.meaning || "",
      diagnosticValueText(issue.value),
    ]) {
      const cell = document.createElement("span");
      cell.textContent = value;
      row.appendChild(cell);
    }
    root.appendChild(row);
  }
}

function renderWholeBodyDiagnostics(group) {
  const root = document.getElementById("diagnosticWholeBody");
  if (!root) return;
  clearNode(root);
  if (!group || !group.available) {
    setText("diagnosticWholeBodyStatus", "不可用");
    appendMuted(root, "未获取到全身状态。");
    return;
  }
  const issues = Array.isArray(group.issues) ? group.issues : [];
  setText("diagnosticWholeBodyStatus", issues.length ? `${issues.length} 项异常` : "正常");
  renderKeyValueTable(root, group.values || {});
}

function renderPhysicalEstopDiagnostics(group) {
  const root = document.getElementById("diagnosticPhysicalEstop");
  if (!root) return;
  clearNode(root);
  if (!group || !group.available) {
    setText("diagnosticPhysicalEstopStatus", "不可用");
    appendMuted(root, "未获取到急停状态。");
    return;
  }
  const issues = Array.isArray(group.issues) ? group.issues : [];
  setText("diagnosticPhysicalEstopStatus", group.label || (issues.length ? `${issues.length} 项异常` : "正常"));
  const fields = Array.isArray(group.fields) ? group.fields : [];
  if (!fields.length) {
    appendMuted(root, "无状态码。");
    return;
  }
  const table = document.createElement("table");
  table.className = "diagnosticTable";
  appendTableHead(table, ["状态码", "值", "含义", "来源"]);
  const tbody = document.createElement("tbody");
  for (const field of fields) {
    const row = document.createElement("tr");
    appendCells(row, [
      field.name,
      diagnosticValueText(field.value),
      field.meaning || "--",
      field.source || "--",
    ]);
    tbody.appendChild(row);
  }
  table.appendChild(tbody);
  root.appendChild(table);
}

function renderJointDiagnostics(rootId, statusId, group) {
  const root = document.getElementById(rootId);
  if (!root) return;
  clearNode(root);
  if (!group || !group.available) {
    setText(statusId, "不可用");
    appendMuted(root, "未获取到关节状态。");
    return;
  }
  const joints = Array.isArray(group.joints) ? group.joints : [];
  setText(statusId, `${joints.length} 个 / 异常 ${Number(group.error_count || 0)}`);
  const table = document.createElement("table");
  table.className = "diagnosticTable";
  appendTableHead(table, [
    "关节",
    "分组",
    "状态",
    "说明",
    "error_code",
    "mode",
    "position_deg",
    "lower_limit_deg",
    "upper_limit_deg",
    "current",
    "velocity",
  ]);
  const tbody = document.createElement("tbody");
  for (const joint of joints) {
    const row = document.createElement("tr");
    if (joint.status === "error") row.className = "diagnosticRowError";
    appendCells(row, [
      joint.name,
      joint.joint_group || "--",
      joint.status === "error" ? "异常" : "正常",
      joint.diagnostic_note || "--",
      diagnosticValueText(joint.error_code),
      diagnosticValueText(joint.mode),
      diagnosticNumberText(joint.position_deg),
      diagnosticNumberText(joint.lower_limit_deg),
      diagnosticNumberText(joint.upper_limit_deg),
      diagnosticNumberText(joint.motor_current),
      diagnosticNumberText(joint.velocity),
    ]);
    tbody.appendChild(row);
  }
  table.appendChild(tbody);
  root.appendChild(table);
}

function renderChassisPowerDiagnostics(group) {
  const root = document.getElementById("diagnosticChassisPower");
  if (!root) return;
  clearNode(root);
  if (!group || !group.available) {
    setText("diagnosticChassisPowerStatus", "不可用");
    appendMuted(root, "未获取到底盘电源状态。");
    return;
  }
  const issues = Array.isArray(group.issues) ? group.issues : [];
  setText("diagnosticChassisPowerStatus", issues.length ? `${issues.length} 项异常` : "正常");
  appendDiagnosticSection(root, "故障", group.fault_values || {});
  appendDiagnosticSection(root, "供电状态", group.power_states || {});
  appendDiagnosticSection(root, "充电口", group.charge_plug || {});
  appendDiagnosticSection(root, "电源板", group.power_board || {});
  const batteries = Array.isArray(group.batteries) ? group.batteries : [];
  if (batteries.length) {
    const title = document.createElement("div");
    title.className = "diagnosticMuted";
    title.textContent = "电池";
    root.appendChild(title);
    const table = document.createElement("table");
    table.className = "diagnosticTable";
    appendTableHead(table, ["#", "SOC", "SOH", "电压", "电流", "温度", "故障"]);
    const tbody = document.createElement("tbody");
    for (const battery of batteries) {
      const row = document.createElement("tr");
      const faults = Array.isArray(battery.faults) ? battery.faults : [];
      if (faults.length) row.className = "diagnosticRowError";
      appendCells(row, [
        Number(battery.index || 0) + 1,
        diagnosticNumberText(battery.soc_percent),
        diagnosticNumberText(battery.soh_percent),
        diagnosticNumberText(battery.voltage_v),
        diagnosticNumberText(battery.current_a),
        diagnosticNumberText(battery.temperature_c),
        faults.map(fault => fault.message || fault.code).join(", ") || "正常",
      ]);
      tbody.appendChild(row);
    }
    table.appendChild(tbody);
    root.appendChild(table);
  }
}

function renderPncTaskDiagnostics(group) {
  const root = document.getElementById("diagnosticPncTask");
  if (!root) return;
  clearNode(root);
  if (!group || !group.available) {
    setText("diagnosticPncStatus", "不可用");
    appendMuted(root, "未获取到 PNC 任务状态。");
    return;
  }
  const issues = Array.isArray(group.issues) ? group.issues : [];
  setText("diagnosticPncStatus", issues.length ? `${issues.length} 项异常` : "正常");
  renderKeyValueTable(root, group.state || {});
}

function appendDiagnosticSection(root, titleText, values) {
  const title = document.createElement("div");
  title.className = "diagnosticMuted";
  title.textContent = titleText;
  root.appendChild(title);
  renderKeyValueTable(root, values || {});
}

function renderKeyValueTable(root, values) {
  const table = document.createElement("table");
  table.className = "diagnosticTable";
  const tbody = document.createElement("tbody");
  for (const key of Object.keys(values || {}).sort()) {
    const row = document.createElement("tr");
    appendCells(row, [key, diagnosticValueText(values[key])]);
    tbody.appendChild(row);
  }
  table.appendChild(tbody);
  root.appendChild(table);
}

function appendTableHead(table, labels) {
  const thead = document.createElement("thead");
  const row = document.createElement("tr");
  appendCells(row, labels, "th");
  thead.appendChild(row);
  table.appendChild(thead);
}

function appendCells(row, values, tagName = "td") {
  for (const value of values) {
    const cell = document.createElement(tagName);
    cell.textContent = diagnosticValueText(value);
    row.appendChild(cell);
  }
}

function appendMuted(root, text) {
  const node = document.createElement("div");
  node.className = "diagnosticMuted";
  node.textContent = text;
  root.appendChild(node);
}

function diagnosticNumberText(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return diagnosticValueText(value);
  return Math.abs(numeric) >= 100 ? numeric.toFixed(1) : numeric.toFixed(4).replace(/0+$/, "").replace(/[.]$/, "");
}

function diagnosticValueText(value) {
  if (value === null || value === undefined || value === "") return "--";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "--";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "object") {
    try {
      return JSON.stringify(value);
    } catch (err) {
      return String(value);
    }
  }
  return String(value);
}

function updateCameraLabel(feed, spec) {
  const node = document.getElementById(`${feed}CameraType`);
  if (node) node.textContent = (spec && spec.camera_type) || "";
}

function updateConsoleTitle(robotSn) {
  const sn = String(robotSn || "").trim();
  const title = sn ? `${sn} · 智元精灵 G2 控制台` : "智元精灵 G2 运动控制台";
  const node = document.getElementById("consoleTitle");
  if (node) node.textContent = title;
  document.title = title;
}

function batterySocText(battery) {
  const soc = Number(battery && battery.soc_percent);
  return Number.isFinite(soc) ? `${soc.toFixed(0)}%` : "--";
}

function batteryChargingState(battery) {
  const state = String((battery && battery.charging_state) || "").trim();
  if (state === "charging" || (battery && battery.is_charging === true)) {
    return "charging";
  }
  if (state === "not_charging" || (battery && battery.is_charging === false)) {
    return "not_charging";
  }
  return "unknown";
}

function batteryStatusCharging(status, batteries) {
  const state = String((status && status.charging_state) || "").trim();
  if (state === "charging" || (status && status.is_charging === true)) return true;
  if (state === "not_charging" || (status && status.is_charging === false)) return false;
  return batteries.some(battery => batteryChargingState(battery) === "charging");
}

function appendBatteryLabel(node, battery, statusCharging) {
  node.append(document.createTextNode(batterySocText(battery)));
  const state = batteryChargingState(battery);
  const showChargingIcon = state === "charging" || (statusCharging && state === "unknown");
  if (!showChargingIcon) return;
  const icon = document.createElement("span");
  icon.className = "chargingIcon";
  icon.title = "充电中";
  icon.setAttribute("aria-label", "充电中");
  icon.textContent = "⚡";
  node.append(icon);
}

function chargePowerLabel(powerW, prefix = "") {
  const power = Number(powerW);
  if (!Number.isFinite(power) || power <= 0) return null;
  if (power >= 1000) return `${prefix}${(power / 1000).toFixed(1)} kW`;
  return `${prefix}${power.toFixed(0)} W`;
}

function durationLabel(hoursValue) {
  const hours = Number(hoursValue);
  if (!Number.isFinite(hours) || hours < 0) return null;
  const totalMinutes = Math.round(hours * 60);
  const h = Math.floor(totalMinutes / 60);
  const m = totalMinutes % 60;
  if (h <= 0) return `约 ${m} min`;
  if (m === 0) return `约 ${h} h`;
  return `约 ${h} h ${m} min`;
}

function fullTimeLabel(hoursValue) {
  const hours = Number(hoursValue);
  if (!Number.isFinite(hours) || hours < 0) return null;
  if (Math.round(hours * 60) <= 0) return "已满";
  return durationLabel(hoursValue);
}

function runtimeLabel(hoursValue) {
  return durationLabel(hoursValue);
}

function updatePhysicalEstopStatus(status) {
  const node = document.getElementById("physicalEstopStatusButton");
  if (!node) return;
  const rawState = String((status && status.state) || "unknown");
  const state = rawState === "fault" ? "ok" : rawState;
  const validStates = new Set(["ok", "triggered", "unknown"]);
  const normalizedState = validStates.has(state) ? state : "unknown";
  node.classList.remove("ok", "triggered", "fault", "unknown");
  node.classList.add(normalizedState);
  const defaultLabels = {
    ok: "急停正常",
    triggered: "急停已触发",
    unknown: "急停未知",
  };
  node.textContent = rawState === "fault"
    ? defaultLabels.ok
    : (status && status.label ? String(status.label) : defaultLabels[normalizedState]);
  const details = [
    `状态: ${node.textContent}`,
    `req=${status && status.button_req !== undefined ? status.button_req : "--"}`,
    `fault=${status && status.button_fault_state !== undefined ? status.button_fault_state : "--"}`,
  ];
  const powerMode = status && status.evidence && status.evidence.power_mode;
  if (powerMode) {
    details.push(
      `power_state=${powerMode.power_state ?? "--"}(${powerMode.power_state_label || "--"})`
    );
  }
  const errors = status && status.errors ? Object.values(status.errors).filter(Boolean) : [];
  if (errors.length) details.push(`错误: ${errors.join("; ")}`);
  node.title = details.join(" | ");
}

function updateBatteryStatus(status) {
  const node = document.getElementById("batteryStatus");
  if (!node) return;
  const batteries = status && Array.isArray(status.batteries) ? status.batteries.slice(0, 2) : [];
  if (!status || !status.available || batteries.length === 0) {
    node.textContent = "电池 --";
    node.title = status && status.error ? String(status.error) : "电池状态不可用";
    return;
  }
  const charging = batteryStatusCharging(status, batteries);
  const details = [];
  if (charging) {
    const power = chargePowerLabel(status.charge_power_w);
    const fullTime = fullTimeLabel(status.estimated_full_time_h);
    if (power) details.push(power);
    if (fullTime) details.push(`满电 ${fullTime}`);
  } else {
    const power = chargePowerLabel(status.discharge_power_w, "-");
    const runtime = runtimeLabel(status.estimated_runtime_h);
    if (power) details.push(power);
    if (runtime) details.push(`续航 ${runtime}`);
  }
  node.replaceChildren(document.createTextNode("电池 "));
  batteries.forEach((battery, index) => {
    if (index > 0) node.append(document.createTextNode("/"));
    appendBatteryLabel(node, battery, charging);
  });
  if (details.length) {
    node.append(document.createTextNode(`, ${details.join(", ")}`));
  }
  node.title = JSON.stringify(status);
}

function setVideoFeedEnabled(feed, enabled) {
  const config = videoFeeds[feed];
  if (!config) return;
  const nextEnabled = Boolean(enabled);
  videoFeedEnabled[feed] = nextEnabled;
  const img = document.getElementById(config.imgId);
  const canvas = document.getElementById(config.canvasId);
  const button = document.getElementById(config.buttonId);
  const disabled = document.getElementById(config.disabledId);
  if (img) {
    if (nextEnabled) {
      const src = img.dataset.feedSrc || `/video/${encodeURIComponent(feed)}`;
      img.src = `${src}?t=${Date.now()}`;
    } else {
      img.removeAttribute("src");
    }
  }
  if (canvas) canvas.classList.toggle("videoDisabledState", !nextEnabled);
  if (disabled) disabled.classList.toggle("hidden", nextEnabled);
  if (button) {
    button.textContent = nextEnabled ? "关闭" : "开启";
    button.setAttribute("aria-pressed", String(!nextEnabled));
  }
  updateAllVideoToggleButton();
}

function toggleVideoFeed(feed) {
  setVideoFeedEnabled(feed, !videoFeedEnabled[feed]);
}

function updateAllVideoToggleButton() {
  const button = document.getElementById("allVideoToggle");
  if (!button) return;
  const allEnabled = Object.keys(videoFeeds).every(feed => videoFeedEnabled[feed]);
  button.textContent = allEnabled ? "关闭全部预览" : "开启全部预览";
  button.setAttribute("aria-pressed", String(!allEnabled));
  button.disabled = robotCommunicationPaused;
}

function setAllVideoFeedsEnabled(enabled) {
  Object.keys(videoFeeds).forEach(feed => setVideoFeedEnabled(feed, enabled));
  updateAllVideoToggleButton();
}

function toggleAllVideoFeeds() {
  if (robotCommunicationPaused) {
    setLastResult({state: "robot_communication_paused", error: "communication paused", time: new Date().toISOString()});
    return;
  }
  const allEnabled = Object.keys(videoFeeds).every(feed => videoFeedEnabled[feed]);
  setAllVideoFeedsEnabled(!allEnabled);
}

function initializeVideoFeeds() {
  setAllVideoFeedsEnabled(false);
}

function updateVideoRecordingStatus(recording) {
  const active = Boolean(recording && recording.active);
  const status = document.getElementById("videoRecordingStatus");
  const startButton = document.getElementById("startRecordingButton");
  const stopButton = document.getElementById("stopRecordingButton");
  const feedValues = recording && recording.feeds ? Object.values(recording.feeds) : [];
  const frameCount = feedValues.reduce((sum, feed) => sum + Number(feed.frame_count || 0), 0);
  if (status) {
    status.textContent = active ? `录制中 ${frameCount} 帧` : "未录制";
    status.title = recording ? JSON.stringify(recording) : "";
  }
  if (startButton) startButton.disabled = robotCommunicationPaused || recordingInFlight || active;
  if (stopButton) stopButton.disabled = robotCommunicationPaused || recordingInFlight || !active;
}

async function startVideoRecording() {
  if (robotCommunicationPaused) {
    setLastResult({state: "robot_communication_paused", error: "communication paused", time: new Date().toISOString()});
    return;
  }
  if (recordingInFlight) return;
  recordingInFlight = true;
  updateVideoRecordingStatus(statusPayload && statusPayload.video_recording);
  setLastResult({state: "starting_video_recording", time: new Date().toISOString()});
  const res = await fetch("/api/video-recording/start", {method: "POST"}).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: "video_recording_started", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    recordingInFlight = false;
    updateVideoRecordingStatus(statusPayload && statusPayload.video_recording);
  }
}

async function stopVideoRecording() {
  if (robotCommunicationPaused) {
    setLastResult({state: "robot_communication_paused", error: "communication paused", time: new Date().toISOString()});
    return;
  }
  if (recordingInFlight) return;
  recordingInFlight = true;
  updateVideoRecordingStatus(statusPayload && statusPayload.video_recording);
  setLastResult({state: "stopping_video_recording", time: new Date().toISOString()});
  const res = await fetch("/api/video-recording/stop", {method: "POST"}).catch(err => ({ok: false, networkError: err}));
  try {
    if (res.networkError) {
      setLastResult({state: "network_error", error: String(res.networkError), time: new Date().toISOString()});
      return;
    }
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorResult(payload);
      return;
    }
    setLastResult({...payload, state: "video_recording_stopped", time: new Date().toISOString()});
    await refreshStatus();
  } finally {
    recordingInFlight = false;
    updateVideoRecordingStatus(statusPayload && statusPayload.video_recording);
  }
}

function updateEefPosition(payload) {
  const translation = payload && payload.current_pose && payload.current_pose.translation;
  const rotation = payload && payload.current_pose && payload.current_pose.rotation_xyzw;
  const values = Array.isArray(translation) && translation.length >= 3 ? translation : [NaN, NaN, NaN];
  const rpy = quatToRpyRad(rotation);
  document.getElementById("eefX").textContent = meterLabel(values[0]);
  document.getElementById("eefY").textContent = meterLabel(values[1]);
  document.getElementById("eefZ").textContent = meterLabel(values[2]);
  document.getElementById("eefRoll").textContent = signedDegreeLabelFromRad(rpy[0]);
  document.getElementById("eefPitch").textContent = signedDegreeLabelFromRad(rpy[1]);
  document.getElementById("eefYaw").textContent = signedDegreeLabelFromRad(rpy[2]);
}

function updateGripperStatus(payload) {
  const jointName = currentGripperJointName();
  const positions = (payload && payload.current_gripper_positions) || {};
  const currentRad = positions[jointName];
  const currentPercent = gripperRadToOpeningPercent(currentRad);
  const targetRad = openingPercentToGripperRad(selectedGripperOpening);
  const currentText = Number.isFinite(currentPercent)
    ? `当前 ${currentPercent.toFixed(0)}% / ${radLabel(currentRad)}`
    : "当前 --";
  document.getElementById("gripperCurrentValue").textContent =
    `${currentText} · 目标 ${selectedGripperOpening.toFixed(0)}% / ${radLabel(targetRad)}`;
}

function updateBodyHeightStatus(heightStatus) {
  const currentNode = document.getElementById("bodyHeightCurrent");
  const rangeNode = document.getElementById("bodyHeightRange");
  const curveNode = document.getElementById("bodyHeightCurveState");
  if (!currentNode || !rangeNode || !curveNode) return;
  if (!heightStatus || !heightStatus.available) {
    currentNode.textContent = "--";
    rangeNode.textContent = "--";
    curveNode.textContent = heightStatus && heightStatus.error ? heightStatus.error : "不可用";
    renderBodyHeightControls();
    return;
  }
  currentNode.textContent = millimeterLabelFromMeter(heightStatus.current_height_m);
  rangeNode.textContent =
    `${millimeterLabelFromMeter(heightStatus.min_height_m)} ~ ${millimeterLabelFromMeter(heightStatus.max_height_m)}`;
  const curveState = heightStatus.curve_state || {};
  const offset = Number(curveState.max_abs_curve_error_rad);
  const offsetText = Number.isFinite(offset) ? `，偏差 ${degreeLabelFromRad(offset)}` : "";
  curveNode.textContent = curveState.on_curve ? `曲线内${offsetText}` : `偏离曲线${offsetText}`;
  renderBodyHeightControls();
}

function updateBodyShiftStatus(shiftStatus) {
  const xNode = document.getElementById("bodyShiftCurrentX");
  const heightNode = document.getElementById("bodyShiftCurrentHeight");
  const uprightNode = document.getElementById("bodyShiftUprightState");
  if (!xNode || !heightNode || !uprightNode) return;
  if (!shiftStatus || !shiftStatus.available) {
    xNode.textContent = "--";
    heightNode.textContent = "--";
    uprightNode.textContent = shiftStatus && shiftStatus.error ? shiftStatus.error : "不可用";
    renderBodyShiftControls();
    return;
  }
  xNode.textContent = meterLabel(shiftStatus.current_x_m);
  heightNode.textContent = millimeterLabelFromMeter(shiftStatus.current_height_m);
  const error = Number(shiftStatus.upright_error_rad);
  const errorText = Number.isFinite(error) ? `，偏差 ${degreeLabelFromRad(error)}` : "";
  uprightNode.textContent = shiftStatus.upright ? `竖直${errorText}` : `未竖直${errorText}`;
  renderBodyShiftControls();
}

function updateWaistTurnStatus(turnStatus) {
  const currentNode = document.getElementById("waistTurnCurrent");
  const jointNode = document.getElementById("waistTurnJoint");
  const armNode = document.getElementById("waistTurnArmRestore");
  if (!currentNode || !jointNode || !armNode) return;
  if (!turnStatus || !turnStatus.available) {
    currentNode.textContent = "--";
    jointNode.textContent = turnStatus && turnStatus.error ? turnStatus.error : "不可用";
    armNode.textContent = "--";
    renderWaistTurnControls();
    return;
  }
  currentNode.textContent = degreeLabelFromRad(turnStatus.current_angle_rad);
  const controlled = Array.isArray(turnStatus.controlled_joint_names) ? turnStatus.controlled_joint_names : [];
  const restoredArms = Array.isArray(turnStatus.restored_arm_joint_names) ? turnStatus.restored_arm_joint_names : [];
  jointNode.textContent = controlled.join(", ") || "--";
  armNode.textContent = restoredArms.length > 0 ? `${restoredArms.length} 个关节恢复` : "--";
  renderWaistTurnControls();
}

function setStatus(payload) {
  document.getElementById("status").textContent = JSON.stringify(payload, null, 2);
}

function setLastResult(payload) {
  document.getElementById("lastResult").textContent = JSON.stringify(payload, null, 2);
}

function unsafeFallbackDetail(payload) {
  const detail = payload && Object.prototype.hasOwnProperty.call(payload, "detail") ? payload.detail : payload;
  if (!detail || typeof detail !== "object" || Array.isArray(detail)) return null;
  return detail.kind === "unsafe_fallback_confirmation_required" ? detail : null;
}

function confirmUnsafeFallback(payload) {
  const detail = unsafeFallbackDetail(payload);
  if (!detail) return null;
  const context = detail.context || {};
  const fallbackBackends = Array.isArray(context.fallback_backends)
    ? context.fallback_backends.join(", ")
    : "--";
  const lines = [
    "主运动规划链路失败，准备切换到不安全的直接关节 fallback。",
    "",
    `操作：${context.operation || "--"}`,
    `主链路：${context.primary_backend || "--"}`,
    `fallback：${fallbackBackends}`,
    "",
    "fallback 路径不暴露 planner 的环境碰撞、自碰撞和重心/COM 检查。",
    "执行前必须确认智元精灵 G2 周围空间安全，双臂、夹爪和底盘不会发生碰撞。",
    "",
    "确认使用 fallback 继续执行？",
  ];
  if (window.confirm(lines.join("\\n"))) return "confirmed";
  setLastResult({
    state: "cancelled_unsafe_fallback",
    kind: detail.kind,
    context,
    time: new Date().toISOString()
  });
  return "cancelled";
}

function setErrorResult(payload) {
  const detail = payload && Object.prototype.hasOwnProperty.call(payload, "detail") ? payload.detail : payload;
  const time = new Date().toISOString();
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    setLastResult({...detail, state: "error", time});
    return;
  }
  setLastResult({state: "error", error: detail, time});
}

function setJogButtonsDisabled(disabled) {
  const effectiveDisabled = Boolean(disabled || robotCommunicationPaused);
  for (const button of document.querySelectorAll("button[data-jog-button='true'], button[data-joint-button='true'], button[data-chassis-button='true'], button[data-body-height-button='true'], button[data-body-shift-button='true'], button[data-waist-turn-button='true'], button[data-preset-button='true']")) {
    button.disabled = effectiveDisabled;
  }
  if (!effectiveDisabled) {
    updateJointPresetActionButtons();
    renderBodyHeightControls();
    renderBodyShiftControls();
    renderWaistTurnControls();
  }
}

async function boot() {
  if (!(await checkAuthStatus())) return;
  await bootAuthenticated();
}

async function bootAuthenticated() {
  if (appBooted) {
    await refreshStatus();
    return;
  }
  initializeVideoFeeds();
  await refreshStatus();
  await loadPreferences();
  await loadJointPresets();
  renderAxes();
  renderJointControls();
  renderChassisControls();
  renderBodyHeightControls();
  renderBodyShiftControls();
  renderWaistTurnControls();
  setChassisMode("ackermann");
  setControlMode("eef");
  setGripperOpeningValue(selectedGripperOpening);
  syncStatusTimers();
  appBooted = true;
}

document.addEventListener("visibilitychange", () => {
  syncStatusTimers();
  if (!robotCommunicationPaused && !pageHidden()) {
    refreshStatus();
    if (rightPaneView === "diagnostics") refreshDiagnosticsStatus();
  }
});

boot();
</script>
</body>
</html>
"""
