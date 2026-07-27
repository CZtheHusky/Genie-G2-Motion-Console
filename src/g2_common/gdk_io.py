from __future__ import annotations

import time


class GDKContext:
    def __init__(self, skip_lifecycle: bool = False):
        self.skip_lifecycle = skip_lifecycle
        self.gdk = None
        self.robot = None
        self.camera = None
        self.tf = None
        self.pnc = None

    def connect(self) -> None:
        import agibot_gdk  # type: ignore

        self.gdk = agibot_gdk
        if not self.skip_lifecycle:
            result = agibot_gdk.gdk_init()
            if result != agibot_gdk.GDKRes.kSuccess:
                raise RuntimeError(f"GDK init failed: {result}")
        self.robot = agibot_gdk.Robot()
        self.camera = agibot_gdk.Camera()
        self.tf = agibot_gdk.TF()
        self.pnc = agibot_gdk.Pnc()
        time.sleep(2.0)

    def disconnect(self) -> None:
        if self.camera is not None:
            try:
                self.camera.close_camera()
            except Exception:
                pass
        if self.gdk is not None and not self.skip_lifecycle:
            result = self.gdk.gdk_release()
            if result != self.gdk.GDKRes.kSuccess:
                raise RuntimeError(f"GDK release failed: {result}")
