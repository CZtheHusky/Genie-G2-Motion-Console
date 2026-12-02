# 智元精灵 G2 运动控制台

这是一个面向智元精灵 G2 的浏览器运动控制台，用于小步运动控制、上半身姿态调整、底盘小步移动、头部和夹爪控制、相机预览以及本地视频录制。

## 重要声明

本项目仅基于作者接触到的智元精灵 G2 及其当时可用的固件和 SDK 环境开发。不同批次、不同固件或 SDK 版本可能存在差异；后续固件、SDK、接口行为或运动控制链路发生变化时，本项目不保证仍然可用。即使能够运行，也不保证功能表现、运动结果或安全性与当前文档一致。

本项目会触发智元精灵 G2 实机运动。使用者必须自行确认现场安全、G2 实机状态、固件行为和控制参数，并明确知道自己正在执行什么操作。作者和维护者不对任何因使用、修改、部署或误用本项目造成的人身伤害、财产损失、设备损坏、数据损失或其他后果负责。使用本项目即表示使用者自行承担全部风险。

## 安全模型

直接运行 CLI 且未传入 `--enable-motion` 时，后端不会发送真实运动命令。systemd 安装器会默认传入该参数，但不会自动执行任何动作。真实运动必须同时满足：

1. 服务启动时传入 `--enable-motion`。
2. 浏览器操作时手动勾选运动解锁，或 API 请求显式提交 `confirm_motion=true`。

真实运动前，必须确认智元精灵 G2 周围区域安全、物理急停可触达、实机状态正常，并且首次运动使用短距离、低速度、小步长参数。页面里的在线急停按钮只用于请求重启 G2 上的目标服务，不是物理急停的替代品。

## 环境要求

- Python `>=3.10,<3.13`
- `uv`
- 智元精灵 G2 实机控制需要用户自行准备并加载已获授权的 G2 SDK 运行环境
- MP4 视频录制需要 `ffmpeg`

模拟模式不需要智元精灵 G2 SDK，适合界面检查和开发验证。

## 安装

```bash
uv sync
```

智元精灵 G2 实机模式通常需要先加载 G2 SDK 环境。标准路径为：

```bash
source /home/agi/app/env.sh
```

## 运行

模拟模式：

```bash
uv run g2-motion-control-ui --mock --host 127.0.0.1 --port 18765
```

智元精灵 G2 实机只读预览，不启用真实运动：

```bash
source /home/agi/app/env.sh
uv run g2-motion-control-ui --host 0.0.0.0 --port 18765 --auth-token-file <auth-token-file>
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

访问 token 用于保护浏览器和 API 访问，但不能替代网络隔离。条件允许时，优先绑定到 `127.0.0.1` 并通过 SSH 隧道访问：

```bash
uv run g2-motion-control-ui --enable-motion --host 127.0.0.1 --port 18765 --auth-token-file <auth-token-file>
ssh -L 18765:127.0.0.1:18765 <user>@<robot-ip>
```

浏览器打开：

```text
http://127.0.0.1:18765
```

启动前应把 token 单独保存到权限为 `0600` 的文件，并使用 `--auth-token-file <path>`，避免 token 出现在进程参数中。CLI 仍兼容 `--auth-token` 和 `ROBOT_MOTION_CONSOLE_AUTH_TOKEN`，但不建议用于长期部署。

## systemd 安装

### 1. 在机器人上安装

确认已安装 `uv`，且 `/home/agi/app/env.sh` 存在。然后在智元精灵 G2 上进入本仓库目录并运行：

```bash
bash tools/install_g2_motion_control_ui_service.sh
```

默认交互安装过程中按出现的提示完成输入：

1. 安装器询问时，输入自己设定的浏览器/API token。输入过程不会回显。
2. `sudo` 请求管理员权限时，输入机器人用户的 sudo 密码。

安装器不会接收或保存 sudo 密码。token 会保存到仅服务用户可读的 `0600` 文件中，不会写入 systemd unit 或服务进程参数。

安装器默认加载 `/home/agi/app/env.sh`、监听 `127.0.0.1`、启用运动控制能力，并配置在线急停重启 `genie_app.service` 所需的受限权限。SDK 环境路径不同时可用 `--sdk-env PATH` 覆盖；只读部署可传入 `--disable-motion`。

### 2. 选择访问方式

默认安装只监听机器人本机。需要通过 SSH 隧道访问时，在操作电脑上执行：

```bash
ssh -L 18765:127.0.0.1:18765 <机器人用户>@<机器人IP>
```

保持 SSH 连接，然后在操作电脑的浏览器打开：

```text
http://127.0.0.1:18765
```

需要从另一台电脑的浏览器或外部 API 客户端直接访问机器人时，安装时必须显式监听所有网络接口：

```bash
bash tools/install_g2_motion_control_ui_service.sh \
  --host 0.0.0.0
```

不知道机器人 IP 时，可在机器人上执行 `hostname -I` 查看。

安装完成后，在操作电脑打开：

```text
http://<机器人IP>:18765
```

使用安装时设置的 token 登录。监听 `0.0.0.0` 时必须同时使用受控网络、防火墙和高强度 token，不要把控制端口直接暴露到不可信网络。

### 3. 验证并开始使用

在机器人上确认服务状态：

```bash
systemctl is-active robot-motion-console.service
systemctl status --no-pager robot-motion-console.service
```

页面启动时运动解锁默认关闭，不会自动触发运动。登录后应先检查机器人状态、相机和控制参数；确认现场安全后，再手动勾选“运动解锁”。外部 API 请求必须显式提交 `confirm_motion=true` 才会执行真实运动。

页面上的在线急停按钮默认重启 `genie_app.service`；只有目标服务名不同时才需要传入 `--emergency-restart-service '<systemd-service-name>'` 覆盖。安装器会自动生成并用 `visudo` 校验一条只允许服务用户执行 `systemctl restart genie_app.service` 的精确 `NOPASSWD` 规则，因此安装完成后在线急停即可使用。在线急停不依赖 `--enable-motion` 或页面运动解锁，但仍要求通过浏览器/API token 鉴权。服务进程不会接收或保存 sudo 密码，规则也不会授权任意 systemd 操作。具体文件和验证方式见详细使用说明。

## 文档

- [运动控制台图解教程](docs/MOTION_CONTROL_UI_TUTORIAL.md)
- [详细使用说明](docs/MOTION_CONTROL_UI.md)
- [模块说明](src/g2_motion_control_ui/README.md)

## 开发验证

建议使用隔离环境运行检查：

```bash
UV_PROJECT_ENVIRONMENT=.venv-codex-test uv sync --extra dev
UV_PROJECT_ENVIRONMENT=.venv-codex-test uv run python -m unittest tests/test_motion_control_ui.py
UV_PROJECT_ENVIRONMENT=.venv-codex-test uv run g2-motion-control-ui --help
```

GitHub Actions 会在 Python 3.10、3.11、3.12 上重复执行锁文件安装、单元测试、构建和 mock 服务检查。

## 无实机验证边界

自动测试可以验证安装依赖、HTTP 鉴权、运动解锁、控制参数校验、模拟后端、夹爪 API 契约和错误处理。它不能验证任一智元精灵 G2 实机上的 SDK/固件兼容性、DDS 通信、关节方向、夹爪反馈精度、碰撞保护、制动能力或现场安全。

因此，通过本仓库测试不构成智元精灵 G2 的固件兼容性证明或安全认证。首次连接任何 G2 实机前，使用者仍必须核对固件与 SDK、在可触达物理急停的受控环境中使用最小步长逐项验证，并自行承担全部风险。

## 许可证

MIT，见 [LICENSE](LICENSE)。该许可证只覆盖本仓库原创代码，不授予任何第三方 SDK、文档、商标、固件或设备配置的权利。
