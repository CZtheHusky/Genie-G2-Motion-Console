# 智元精灵 G2 运动控制台使用说明

该工具提供一个本地网页界面，用于对智元精灵 G2 进行小步运动控制、上半身姿态调整、底盘移动、头部和夹爪控制、相机预览和本地录像。本工具不面向其他机器人型号。

各区域和按钮的使用方法见[运动控制台图解教程](MOTION_CONTROL_UI_TUTORIAL.md)。

## 安全策略

直接运行 CLI 时，默认不允许真实运动，控制动作只会计算目标并返回 dry-run。systemd 安装器默认添加 `--enable-motion`，但不会自动执行任何动作。

真实运动必须同时满足两个条件：

1. 服务启动时添加 `--enable-motion`。
2. 网页操作时在标题右侧勾选“运动解锁”，或 API 请求显式提交 `confirm_motion=true`。

如果任一条件不满足，对应请求不会向智元精灵 G2 下发真实运动命令。

真实操作前必须完成现场安全确认：智元精灵 G2 周围空间清空、物理急停可触达、负载和夹具状态明确、首个动作使用最小步长。页面里的在线急停按钮不是物理急停的替代。

## 启动方式

本地模拟模式：

```bash
uv run g2-motion-control-ui --mock --host 127.0.0.1 --port 18765
```

智元精灵 G2 实机只读/预览，不启用真实运动：

```bash
source /home/agi/app/env.sh
uv run g2-motion-control-ui --host 0.0.0.0 --port 18765 --auth-token-file <auth-token-file>
```

允许真实运动：

```bash
source /home/agi/app/env.sh
uv run g2-motion-control-ui --enable-motion --host 0.0.0.0 --port 18765 --auth-token-file <auth-token-file>
```

更安全的部署方式是监听 `127.0.0.1` 并通过 SSH 隧道访问：

```bash
uv run g2-motion-control-ui --enable-motion --host 127.0.0.1 --port 18765 --auth-token-file <auth-token-file>
ssh -L 18765:127.0.0.1:18765 <user>@<robot-ip>
```

浏览器打开：

```text
http://127.0.0.1:18765
```

设置访问 token 后，网页首次打开会要求输入 token；未认证请求访问 API 或视频流会返回 401。脚本访问也可以使用 `X-Auth-Token: <token>` 或 `Authorization: Bearer <token>`。token 文件应限制为服务用户可读并设置为 `0600`：

```bash
uv run g2-motion-control-ui --auth-token-file <auth-token-file> --host 127.0.0.1 --port 18765
```

访问 token 不能替代网络隔离。监听 `0.0.0.0` 时，应额外配置防火墙或受控网络，避免把机器人控制接口直接暴露到不可信网络。

## 页面功能

页面提供以下控制区：

- EEF 控制：按当前选择的手臂做小步平移、旋转和夹爪开合。
- 关节位置控制：对支持的上半身关节做小步角度调整。
- 高度控制：沿内置高度辅助曲线做小步升降。
- 前后控制：沿内置前后辅助曲线做小步移动。
- 转动控制：做小步腰部转动。
- 底盘控制：做小步平移和转向。
- 预设姿态：读取内置或用户保存的姿态，并在确认后恢复。
- 相机预览：查看头部、左手和右手视角。
- 录像：将相机流保存为本地 MP4 文件。
- 诊断：展示可读取到的智元精灵 G2 状态、关节状态、电池状态和急停状态。

具体可用能力取决于所连接智元精灵 G2 的固件、SDK 和运行环境。页面显示的状态和错误只用于辅助判断，不能替代现场安全检查。

## 夹爪完成确认 API

`POST /api/gripper` 的普通网页请求默认会在命令被接受后立即返回。自动化调用方如果需要同步等待实际夹爪反馈，可以发送：

```json
{
  "arm": "left",
  "opening_percent": 0,
  "confirm_motion": true,
  "wait_for_completion": true,
  "completion_mode": "target_or_stable",
  "completion_timeout_s": 10
}
```

完成能力由 `GET /api/status?sections=base,gripper` 的 `gripper_control.completion_confirmation` 声明，当前 `schema_version=1`。服务会轮询智元精灵 G2 SDK 的末端状态反馈来判断夹爪实际位置。

- `target`：实际位置与目标误差不超过 `0.03 rad`，并连续满足 3 个样本。
- `target_or_stable`：先按 `target` 判断；仅当命令方向为闭合时，还允许夹爪沿闭合方向移动至少 `0.02 rad` 后，在 `0.5 s` 窗口内位置波动不超过 `0.01 rad`。
- 轮询周期为 `0.10 s`；`completion_timeout_s` 必须在 `0.5..60 s`。
- 反馈缺失、读取异常或超时不会撤销已经下发的夹爪命令，但 `completion.status` 会是 `error/timeout`，调用方应阻止后续动作。

`reason=stable_before_target` 只能说明夹爪在闭合途中稳定受阻。它通常能覆盖物体阻止完全闭合的抓取场景，也可能来自机械卡滞，因此不能单独作为“已抓到指定物体”的严格证明。若业务需要区分物体与卡滞，还需要结合经实物标定的力、电流、视觉或其他传感器。

## 持久化

UI 偏好默认保存到当前用户配置目录。可以通过启动参数覆盖：

```bash
uv run g2-motion-control-ui --preferences-path <preferences-json>
```

自定义姿态默认保存到当前用户配置目录。可以通过启动参数覆盖：

```bash
uv run g2-motion-control-ui --saved-preset-dir <saved-preset-dir>
```

录像默认保存到本地录像目录。可以通过启动参数覆盖：

```bash
uv run g2-motion-control-ui --recording-dir <recording-dir> --recording-fps 12.5
```

## 高级参数

以下参数通常只在已经确认所连接智元精灵 G2 的固件和 SDK 接口行为时使用：

- `--control-backend`
- `--preset-restore-backend`
- `--head-backend`
- `--chassis-backend`
- `--gripper-backend`
- `--linear-presets-mm`
- `--angular-presets-deg`
- `--body-height-presets-mm`
- `--body-shift-presets-mm`
- `--waist-turn-presets-deg`
- `--chassis-distance-presets-m`
- `--chassis-yaw-presets-deg`
- `--body-shift-max-height-drift-m`
- `--emergency-restart-service`
- `--battery-capacity-wh`

不了解所连接智元精灵 G2 的固件和 SDK 行为时，不应修改默认后端。部分兼容后端可能缺少规划器碰撞检查；页面在进入高风险回退路径前会要求二次确认，但二次确认不能替代现场安全判断。

## systemd 部署

### 部署前检查

在智元精灵 G2 上确认以下命令均成功：

```bash
command -v uv
test -f /home/agi/app/env.sh
systemctl status --no-pager genie_app.service
```

安装脚本必须从完整的仓库检出目录运行。默认情况下，它会自动使用当前仓库路径、当前用户或 `SUDO_USER`、`/home/agi/app/env.sh`、端口 `18765` 和 `genie_app.service`，这些参数不需要手动重复指定。

### 执行安装

在机器人上的仓库目录中运行：

```bash
bash tools/install_g2_motion_control_ui_service.sh
```

安装过程中的交互顺序如下：

1. 未通过文件或环境变量预先提供 token 时，安装器提示 `browser/API auth token`；输入自己设定的高强度 token，输入不会回显。
2. 当前用户不是 root 且 sudo 凭据未缓存时，系统 `sudo` 会提示输入机器人用户的 sudo 密码。
3. 安装器写入 token、systemd unit 和受限 sudoers 规则，随后启用并启动 `robot-motion-console.service`。
4. 安装器等待本机鉴权状态接口响应，并打印最终服务状态。

sudo 密码只由系统 `sudo` 读取，不会进入安装脚本参数、systemd unit、配置文件或服务进程。token 安装到 `/var/lib/robot-motion-console/robot-motion-console/auth-token`，目录权限为 `0700`、文件权限为 `0600`。

安装器默认向服务传入 `--enable-motion`。该参数只开放后端运动能力，不会在服务启动时触发动作；页面启动时运动解锁仍然关闭。只读部署可传入 `--disable-motion`。

### 本机或 SSH 隧道访问

默认监听地址是 `127.0.0.1`。从操作电脑建立 SSH 隧道：

```bash
ssh -L 18765:127.0.0.1:18765 <机器人用户>@<机器人IP>
```

保持 SSH 连接，在操作电脑浏览器打开：

```text
http://127.0.0.1:18765
```

### 远程浏览器或 API 直接访问

需要从另一台电脑直接访问时，在安装命令中显式指定：

```bash
bash tools/install_g2_motion_control_ui_service.sh \
  --host 0.0.0.0
```

不知道机器人 IP 时，可在机器人上执行：

```bash
hostname -I
```

然后在操作电脑访问：

```text
http://<机器人IP>:18765
```

外部 API 客户端使用同一地址，并通过 `X-Auth-Token` 或 `Authorization: Bearer` 提供安装时设置的 token。未认证请求会返回 401。对外监听时必须使用受控网络、防火墙和高强度 token，不要将端口 `18765` 直接暴露到不可信网络。

### 安装后验证

在机器人上执行：

```bash
systemctl is-active robot-motion-console.service
systemctl status --no-pager --full robot-motion-console.service
sudo journalctl -u robot-motion-console.service -n 100 --no-pager
```

`systemctl is-active` 应返回 `active`。浏览器登录后先检查机器人状态、相机画面和控制参数；确认现场安全后，再勾选“运动解锁”。页面请求只有在解锁后才会执行真实运动；外部 API 请求必须显式提交 `confirm_motion=true`。

常用选项：

- `--repo-dir PATH`：智元精灵 G2 上的仓库目录。
- `--sdk-env PATH`：智元精灵 G2 SDK 环境脚本路径，默认 `/home/agi/app/env.sh`。
- `--user USER`：systemd 服务用户。
- `--service-name NAME`：systemd unit 名称。
- `--host HOST`、`--port PORT`：监听地址和端口。
- `--auth-token-file PATH`：从现有文件读取浏览器/API token；未提供时在终端中隐藏输入。
- `--emergency-restart-service NAME`：页面在线重启按钮操作的 systemd 服务名，默认 `genie_app.service`。
- `--enable-motion`：允许真实运动，安装器默认启用；仍需页面解锁或 API 传入 `confirm_motion=true`。
- `--disable-motion`：让安装后的服务保持只读/dry-run 模式。
- `--extra-arg ARG`：追加传给 UI 进程的参数。
- `--dry-run`：打印 unit 和在线急停 sudoers 规则，不写入系统。

重新运行安装器可以更新监听地址、端口、SDK 环境、服务用户或 token。使用自定义 `--service-name NAME.service` 时，token 路径相应变为 `/var/lib/robot-motion-console/NAME/auth-token`。

### 在线重启权限

在线急停默认操作 `genie_app.service`。如果 UI 服务不是 root，安装器会根据本机 `systemctl` 的绝对路径生成以下形式的权限规则，先用 `visudo` 校验，再以 `0440` 权限安装到 `/etc/sudoers.d/robot-motion-console-<UI服务名>`：

```text
<service-user> ALL=(root) NOPASSWD: /usr/bin/systemctl restart genie_app.service
```

安装过程中，用户只需要按系统 `sudo` 的正常提示输入管理员密码。该密码由 `sudo` 读取，安装器和 UI 服务都不会接收或保存，也不会使用 `sudo -S`。安装完成后，在线急停通过上述精确规则执行，不再要求输入密码。

在线急停不依赖 `--enable-motion` 或页面运动解锁，因此使用 `--disable-motion` 的只读安装也能使用；设置访问 token 后，页面和 API 仍必须先通过鉴权。

不要授予无参数限制的 `systemctl` 或通用 shell 免密权限。可以使用以下命令检查服务用户只能执行预期操作；注意该命令会实际重启目标服务：

```bash
sudo -u <service-user> sudo -n /usr/bin/systemctl restart genie_app.service
```

在线重启只是停止并重新启动配置的服务，不是物理急停的替代品。

### 常见问题

- 浏览器无法连接：确认使用了与部署方式一致的地址；直接远程访问必须安装为 `--host 0.0.0.0`，并确认防火墙允许端口 `18765`。
- 页面返回 401：使用安装时设置的 token 重新登录，外部 API 请求需携带认证头。
- 页面能打开但动作只返回 dry-run：确认安装时未使用 `--disable-motion`，并确认页面已解锁或 API 请求包含 `confirm_motion=true`。
- 服务启动失败并报告 SDK 导入错误：确认 `/home/agi/app/env.sh` 存在且适用于当前固件；路径不同则重新安装并传入 `--sdk-env PATH`。
- 在线急停报告权限错误：重新运行安装器，让其重新校验并安装目标服务对应的受限 sudoers 规则。
- 相机可预览但无法录像：确认系统已安装 `ffmpeg`，并检查录像目录的写权限和剩余空间。

## 无实机验证边界

本仓库的自动测试覆盖 Python 3.10、3.11、3.12 下的依赖安装、HTTP 鉴权、mock 控制、参数校验、夹爪完成确认契约、安装器 dry-run 和构建。自动测试不连接智元精灵 G2 实机，不能证明任何 G2 固件或 SDK 版本的兼容性、DDS topic 可用性、真实关节方向、夹爪反馈准确性、碰撞保护或制动安全。

通过 CI 只表示软件层检查通过，不构成智元精灵 G2 的固件兼容性证明或安全认证。用户必须在受控现场使用最小步长逐项验证，并确保物理急停始终可触达。
