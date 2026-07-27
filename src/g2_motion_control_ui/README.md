# 智元精灵 G2 运动控制台模块

`g2_motion_control_ui` 提供面向智元精灵 G2 的浏览器运动控制台，用于小步运动控制、上半身姿态调整、底盘小步移动、头部和夹爪控制、相机预览和录像。

该模块面向高风险现场操作。直接运行 CLI 时默认不允许真实运动；启动时需要 `--enable-motion`，页面操作还需要手动勾选运动解锁，API 请求则需要显式提交 `confirm_motion=true`，后端才会发送真实运动命令。仓库中的 systemd 安装器默认传入 `--enable-motion`，但页面启动时仍保持未解锁。建议绑定到 `127.0.0.1` 并通过 SSH 隧道访问；如必须监听 `0.0.0.0`，应提供访问 token。

## 安全声明

智元精灵 G2 的固件兼容性、授权边界和风险免责声明见仓库根目录 [README.md](../../README.md)。使用 G2 实机前必须先阅读并接受该声明。

## 启动方式

本地模拟模式：

```bash
uv run g2-motion-control-ui --mock --host 127.0.0.1 --port 18765
```

智元精灵 G2 实机只读/预览使用，不启用真实运动：

```bash
source /home/agi/app/env.sh
uv run g2-motion-control-ui \
  --host 0.0.0.0 \
  --port 18765 \
  --auth-token-file <auth-token-file>
```

智元精灵 G2 实机控制：

```bash
source /home/agi/app/env.sh
uv run g2-motion-control-ui \
  --enable-motion \
  --host 0.0.0.0 \
  --port 18765 \
  --auth-token-file <auth-token-file>
```

访问 token 只做浏览器/API 访问控制，不能替代网络隔离。
长期运行时应使用 `--auth-token-file <path>`，并将文件权限设为 `0600`，避免 token 出现在服务进程参数中。

## 常用参数

- `--mock`：只启动界面和模拟后端，不连接智元精灵 G2 实机。
- `--enable-motion`：允许后端在页面解锁后发送真实运动命令。
- `--host`、`--port`：设置监听地址和端口。
- `--auth-token`：直接设置浏览器/API 访问 token，仅为兼容保留，不建议长期部署使用。
- `--auth-token-file`：从文件读取浏览器/API 访问 token。
- `--preferences-path`：指定 UI 偏好保存路径。
- `--saved-preset-dir`：指定自定义姿态保存目录。
- `--recording-dir`：指定录像目录。
- `--recording-fps`：指定录像帧率。
- `--emergency-restart-service`：设置在线急停按钮操作的 systemd 服务，默认 `genie_app.service`；使用仓库安装器部署时会自动安装只允许重启该服务的 `NOPASSWD` 规则。

高级后端选择参数保留给已经确认所连接智元精灵 G2 的固件和 SDK 接口行为的用户使用。不了解该实机的固件和 SDK 行为时，不应修改默认后端。

## systemd 安装

作为常驻服务安装时，请直接按照仓库根目录的 [systemd 安装流程](../../README.md#systemd-安装) 操作。完整的本机访问、SSH 隧道、远程浏览器/API 访问、token、sudo、在线急停和故障排查说明见 [详细使用说明](../../docs/MOTION_CONTROL_UI.md#systemd-部署)。

## 能力边界

- EEF、预设恢复、升降、前后、转动和底盘控制都可能触发真实运动，必须先完成现场安全确认。
- 在线急停按钮不依赖 `--enable-motion` 或页面运动解锁，但仍受访问 token 鉴权保护；它不是物理急停的替代。
- 服务不保存 sudo 密码，在线急停不会回退到密码式 sudo；安装器会用系统标准 sudo 认证配置精确的重启权限。
- `--mock` 只用于 UI 和测试，不连接智元精灵 G2 实机，也不会读取真实相机或机器人状态。
- 部分兼容控制链路可能缺少规划器碰撞检查；进入高风险回退路径前，页面会要求二次确认。
- 自动测试和 mock 验证不构成智元精灵 G2 的固件兼容性证明或机器人安全认证。

## 夹爪完成确认 API

`GET /api/status?sections=base,gripper` 会在 `gripper_control.completion_confirmation` 中声明 schema 1 和 `target`、`target_or_stable` 两种模式。`POST /api/gripper` 的普通网页请求保持即时返回；需要等待实际反馈的调用方必须同时发送：

```json
{
  "wait_for_completion": true,
  "completion_mode": "target_or_stable",
  "completion_timeout_s": 10
}
```

`target` 要求连续 3 个样本处于 `0.03 rad` 目标误差内；`target_or_stable` 仅在闭合运动时额外允许夹爪沿闭合方向移动至少 `0.02 rad` 后，在 `0.5 s` 内波动不超过 `0.01 rad`。响应中的 `completion.status` 只有 `succeeded` 才表示完成确认通过。

`stable_before_target` 表示闭合途中稳定受阻，可用于覆盖夹住物体后无法到达完全闭合目标的情况，但同样可能由机械卡滞产生，不是物体抓取的独立证明。调用方应把 timeout、反馈缺失和错误状态按失败处理。

## 相关文档

- [详细使用说明](../../docs/MOTION_CONTROL_UI.md)

## 主要文件

- `cli.py`：服务启动入口和 CLI 参数到 `MotionControlConfig` 的组装。
- `server.py`：FastAPI 应用、网页界面、REST API 和视频接口。
- `controller.py`：运动控制、后端选择、状态读取、安全检查和回退处理。
- `config.py`：运动、相机、预设、录像和机器人身份配置。
- `preferences.py`：UI 偏好、步长、活动手臂和后端选择持久化。
- `joint_presets.py`：内置/保存预设读取、关节限制和预设格式。
- `paths.py`：默认配置和预设路径。
- `video.py`、`recording.py`：相机帧转换、视频预览和 MP4 录像。
- `body_height.py`、`body_shift.py`：上半身高度和前后移动轨迹辅助。
