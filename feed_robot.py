#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MyCobot 280 Pi - 按键控制 + 坐标查询

功能说明：
- on/off：控制上电、断电；
- now：实时打印当前 TCP 坐标；
- btn：进入按键控制模式，每两个按键控制一个关节顺/逆时针微调；
- q：退出程序。
"""

from pymycobot.mycobot280 import MyCobot280
import math
import termios
import tty
import sys
import time

SERIAL_PORT = "/dev/ttyAMA0"
BAUD = 1000000
ANGLE_STEP = 2.0          # 每次按键关节调整的角度
HOME_ANGLES = [-0.9, -45.0, -47.0, -0.6, 44.0, 0.7]  # 基准姿态，可按实际示教修改
METER_TO_MM = 1000.0
DEFAULT_ORIENTATION_DEG = [
    math.degrees(v) for v in (3.0206, 0.7761, -1.695)
]
HOME_COORDS_FALLBACK = [245.6, -38.8, 170.6, *DEFAULT_ORIENTATION_DEG]
FEED_PATH_TEMPLATE = [
    {"name": "pose_A", "type": "home", "speed": 35, "wait": 1.0},
    {"name": "pose_B", "position_m": [0.12, 0.15, 0.16], "speed": 28, "wait": 1.0},
    {"name": "scoop_1", "position_m": [0.111, 0.132, 0.0948], "speed": 15, "wait": 1.0},
    {"name": "scoop_2", "position_m": [0.11475, 0.138, 0.0819], "speed": 12, "wait": 1.0},
    {"name": "scoop_3", "position_m": [0.1185, 0.146, 0.072], "speed": 12, "wait": 1.0},
    {"name": "scoop_4", "position_m": [0.1203, 0.1572, 0.0844], "speed": 15, "wait": 1.0},
    {"name": "scoop_5", "position_m": [0.1218, 0.172, 0.102], "speed": 18, "wait": 1.0},
    {"name": "pose_C_lifted", "position_m": [0.12, 0.15, 0.16], "speed": 25, "wait": 1.0},
    {"name": "pose_D_mid_air", "position_m": [0.095, 0.15, 0.305], "speed": 30, "wait": 1.0},
    {"name": "pose_E_final", "position_m": [0.07, 0.15, 0.29], "speed": 18, "wait": 2.0},
]

def connect():
    mc = MyCobot280(SERIAL_PORT, BAUD)
    try:
        if mc.get_fresh_mode() != 1:
            mc.set_fresh_mode(1)
            time.sleep(0.2)
    except Exception:
        pass
    return mc

def power_on(mc):
    mc.power_on()
    time.sleep(0.5)
    try:
        if mc.get_fresh_mode() != 1:
            mc.set_fresh_mode(1)
            time.sleep(0.2)
    except Exception:
        pass
    print("[POWER] 已上电。")

def power_off(mc):
    mc.power_off()
    time.sleep(0.5)
    print("[POWER] 已断电。")

def move_home(mc, speed=50):
    """校准到基准姿态，并等待其到位。"""
    try:
        mc.send_angles(HOME_ANGLES, speed)
        print(f"[HOME] 正在移动到基准姿态: {HOME_ANGLES}")
        time.sleep(2.5)
    except Exception as exc:
        print(f"[HOME] 发送基准姿态失败: {exc}")

def get_coords_checked(mc):
    coords = mc.get_coords()
    if not isinstance(coords, (list, tuple)) or len(coords) != 6:
        raise RuntimeError(f"读取坐标失败: {coords}")
    return [float(v) for v in coords]

def show_current(mc):
    coords = get_coords_checked(mc)
    print(f"[NOW] 坐标: {coords}")
    try:
        angles = mc.get_angles()
        if isinstance(angles, (list, tuple)) and len(angles) == 6:
            angs = [float(a) for a in angles]
            print(f"[NOW] 关节角: {angs}")
        else:
            print(f"[NOW] 关节角读取异常: {angles}")
    except Exception as exc:
        print(f"[NOW] 关节角读取失败: {exc}")

def read_single_key():
    """无回车读取单个字符。"""
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
    return ch

def button_control(mc):
    """
    按键映射：
      J1: q / a
      J2: w / s
      J3: e / d
      J4: r / f
      J5: t / g
      J6: y / h
    按 ESC 或 空格 退出。
    """
    mapping = {
        "q": (0, +1), "a": (0, -1),
        "w": (1, +1), "s": (1, -1),
        "e": (2, +1), "d": (2, -1),
        "r": (3, +1), "f": (3, -1),
        "t": (4, +1), "g": (4, -1),
        "y": (5, +1), "h": (5, -1),
    }

    current_angles = None
    last_data = None
    for attempt in range(10):
        try:
            data = mc.get_angles()
        except Exception as exc:
            print(f"[BTN] 读取关节角失败: {exc}")
            return
        last_data = data
        if isinstance(data, (list, tuple)) and len(data) == 6 and all(isinstance(a, (int, float)) for a in data):
            current_angles = [float(a) for a in data]
            break
        time.sleep(0.2)

    if current_angles is None:
        print(f"[BTN] 关节角格式异常: {last_data}")
        return
    print("[BTN] 进入按键控制模式，按 q/a/w/s/... 控制各关节，空格或 ESC 退出。")

    while True:
        key = read_single_key()
        if key in ("\x1b", " "):  # ESC 或 空格
            print("\n[BTN] 退出按键控制模式。")
            break

        if key.lower() not in mapping:
            continue

        joint_idx, direction = mapping[key.lower()]
        desired_angle = current_angles[joint_idx] + direction * ANGLE_STEP
        try:
            mc.send_angle(joint_idx + 1, desired_angle, 40)
            time.sleep(0.05)
            try:
                latest = mc.get_angles()
                if isinstance(latest, (list, tuple)) and len(latest) == 6:
                    current_angles = [float(a) for a in latest]
                else:
                    current_angles[joint_idx] = desired_angle
            except Exception:
                current_angles[joint_idx] = desired_angle
            print(f"\r[BTN] J{joint_idx+1} -> {current_angles[joint_idx]:.2f}°", end="", flush=True)
        except Exception as exc:
            print(f"\n[BTN] 发送角度失败（可能触发固件限位）: {exc}")
            try:
                latest = mc.get_angles()
                if isinstance(latest, (list, tuple)) and len(latest) == 6:
                    current_angles = [float(a) for a in latest]
                    print(f"[BTN] 当前固件角度: J{joint_idx+1} = {current_angles[joint_idx]:.2f}°")
            except Exception:
                pass

def build_feed_sequence(mc):
    """根据模板构造当前喂饭路径坐标，默认为米转毫米并沿用 home 姿态。"""
    orientation = DEFAULT_ORIENTATION_DEG[:]
    home_coords = None
    try:
        coords = mc.get_coords()
        if isinstance(coords, (list, tuple)) and len(coords) == 6:
            home_coords = [float(v) for v in coords]
            orientation = home_coords[3:]
    except Exception:
        home_coords = None

    if home_coords is None:
        home_coords = HOME_COORDS_FALLBACK[:]

    steps = []
    for template in FEED_PATH_TEMPLATE:
        step = {
            "name": template.get("name", "step"),
            "speed": template.get("speed", 30),
            "wait": template.get("wait", 1.0),
        }
        orient = template.get("orientation_deg")
        orient_list = orient[:] if isinstance(orient, (list, tuple)) else orientation[:]

        if template.get("type") == "home":
            step["coords"] = home_coords[:]
        else:
            pos_m = template.get("position_m")
            if pos_m is None:
                raw_coords = template.get("coords")
                if isinstance(raw_coords, (list, tuple)) and len(raw_coords) == 6:
                    step["coords"] = [float(v) for v in raw_coords]
                else:
                    step["coords"] = home_coords[:3] + orient_list
            else:
                pos_mm = [float(v) * METER_TO_MM for v in pos_m]
                step["coords"] = pos_mm + list(orient_list)
        steps.append(step)
    return steps

def _format_coords(values):
    return ", ".join(f"{v:.2f}" for v in values)

def _feed_step_prompt(mc, step, default_wait):
    """到达路点后进入交互，等待用户指令。"""
    name = step.get("name", "unknown")
    while True:
        prompt = (
            f"[FEED] [{name}] 指令("
            "next=继续/回车, again=重发, offset/set, speed, wait, show, now, help, abort): "
        )
        try:
            raw = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[FEED] 接收到退出信号，停止路径。")
            return "abort"

        if not raw:
            time.sleep(step.get("wait", default_wait))
            return "next"

        tokens = raw.split()
        command = tokens[0].lower()

        if command in ("next", "n"):
            time.sleep(step.get("wait", default_wait))
            return "next"
        if command in ("abort", "q"):
            print("[FEED] 用户终止路径。")
            return "abort"
        if command in ("again", "r"):
            try:
                mc.send_coords(step["coords"], step.get("speed", 30), 1)
                print(f"[FEED] 已重发 {name}: {_format_coords(step['coords'])}")
            except Exception as exc:
                print(f"[FEED] 重发失败: {exc}")
            continue
        if command == "offset":
            if len(tokens) != 7:
                print("[FEED] offset 需要 6 个增量，单位 mm/deg。")
                continue
            try:
                delta = [float(v) for v in tokens[1:]]
            except ValueError:
                print("[FEED] 无法解析 offset 数值。")
                continue
            step["coords"] = [c + d for c, d in zip(step["coords"], delta)]
            try:
                mc.send_coords(step["coords"], step.get("speed", 30), 1)
                print(f"[FEED] 新坐标: {_format_coords(step['coords'])}")
            except Exception as exc:
                print(f"[FEED] 发送新坐标失败: {exc}")
            continue
        if command == "set":
            if len(tokens) != 7:
                print("[FEED] set 需要 6 个坐标，单位 mm/deg。")
                continue
            try:
                new_coords = [float(v) for v in tokens[1:]]
            except ValueError:
                print("[FEED] 无法解析 set 数值。")
                continue
            step["coords"] = new_coords
            try:
                mc.send_coords(step["coords"], step.get("speed", 30), 1)
                print(f"[FEED] 坐标更新为: {_format_coords(step['coords'])}")
            except Exception as exc:
                print(f"[FEED] 发送更新坐标失败: {exc}")
            continue
        if command == "speed":
            if len(tokens) != 2:
                print("[FEED] speed 需要 1 个数值。")
                continue
            try:
                step["speed"] = float(tokens[1])
                print(f"[FEED] {name} 速度已调整为 {step['speed']}")
            except ValueError:
                print("[FEED] 无法解析速度。")
            continue
        if command == "wait":
            if len(tokens) != 2:
                print("[FEED] wait 需要 1 个数值。")
                continue
            try:
                wait_time = max(0.0, float(tokens[1]))
                step["wait"] = wait_time
                print(f"[FEED] {name} 停留时间调整为 {wait_time}s")
            except ValueError:
                print("[FEED] 无法解析停留时间。")
            continue
        if command in ("show", "info"):
            print(
                f"[FEED] {name} -> coords[{_format_coords(step['coords'])}], "
                f"speed={step.get('speed', 30)}, wait={step.get('wait', default_wait)}"
            )
            continue
        if command in ("now", "status"):
            try:
                show_current(mc)
            except Exception as exc:
                print(f"[FEED] 获取当前状态失败: {exc}")
            continue
        if command == "help":
            print("指令说明：")
            print("  next/n/回车: 执行下一步")
            print("  again/r: 重新发送当前路点")
            print("  offset dx dy dz dRx dRy dRz: 在当前坐标基础上微调")
            print("  set x y z Rx Ry Rz: 直接设置当前路点坐标")
            print("  speed v: 调整该路点速度")
            print("  wait t: 调整该路点停留秒数")
            print("  show/info: 查看该路点参数")
            print("  now/status: 查询机械臂当前位姿")
            print("  abort/q: 结束路径执行")
            continue

        print(f"[FEED] 未知指令: {raw}，输入 help 查看可用命令。")

def execute_feed_path(mc, default_wait=2.0):
    print("[FEED] 开始执行喂饭路径。")
    print("[FEED] 路点支持交互调整，输入 help 查看指令。")
    dynamic_steps = build_feed_sequence(mc)
    index = 0
    while index < len(dynamic_steps):
        step = dynamic_steps[index]
        name = step.get("name", f"step_{index}")
        coords = step.get("coords", [])
        speed = step.get("speed", 30)
        wait_time = step.get("wait", default_wait)

        try:
            mc.send_coords(coords, speed, 1)
            print(
                f"[FEED] -> {name}: {_format_coords(coords)} @ speed {speed}, "
                f"default wait {wait_time}s"
            )
        except Exception as exc:
            print(f"[FEED] 路点 {name} 发送失败: {exc}")

        action = _feed_step_prompt(mc, step, default_wait)
        if action == "abort":
            return
        index += 1

    try:
        mc.send_angles(HOME_ANGLES, 40)
        print(f"[FEED] -> home: {_format_coords(HOME_ANGLES)} @ speed 40")
    except Exception as exc:
        print(f"[FEED] 返回 home 失败: {exc}")

def execute_feed_path_auto(mc, loops=None, default_wait=1.0):
    target_desc = "无限循环" if loops is None else f"循环 {loops} 次"
    print(f"[FEED] 连续执行模式启动（{target_desc}）。按 Ctrl+C 可提前终止。")
    cycle = 0
    try:
        while loops is None or cycle < loops:
            cycle += 1
            print(f"[FEED] ===== 开始第 {cycle} 轮 =====")
            steps = build_feed_sequence(mc)
            for step in steps:
                name = step.get("name", f"step_{cycle}")
                coords = step.get("coords", [])
                speed = step.get("speed", 30)
                wait_time = step.get("wait", default_wait)
                try:
                    mc.send_coords(coords, speed, 1)
                    print(
                        f"[FEED] -> {name}: {_format_coords(coords)} @ speed {speed}, "
                        f"wait {wait_time}s"
                    )
                except Exception as exc:
                    print(f"[FEED] 路点 {name} 执行失败: {exc}")
                    return
                time.sleep(wait_time)
            try:
                mc.send_angles(HOME_ANGLES, 40)
                print(f"[FEED] 第 {cycle} 轮回到 home。")
                time.sleep(1.0)
            except Exception as exc:
                print(f"[FEED] 回 home 失败: {exc}")
                return
    except KeyboardInterrupt:
        print("\n[FEED] 检测到用户中断，停止连续执行。")
    finally:
        try:
            mc.send_angles(HOME_ANGLES, 40)
            print(f"[FEED] 连续模式结束，复位 home：{_format_coords(HOME_ANGLES)}")
        except Exception as exc:
            print(f"[FEED] 结束时复位失败: {exc}")

def print_menu():
    print("\n=== MyCobot 280 Pi 按键控制 ===")
    print("命令：")
    print("  on    -> 上电")
    print("  off   -> 断电")
    print("  home  -> 移动到基准姿态并校准")
    print("  now   -> 打印当前坐标")
    print("  feed  -> 执行喂饭路径（逐点交互可调）")
    print("  feedloop -> 连续执行喂饭路径（可设循环次数）")
    print("  btn   -> 进入按键控制模式")
    print("  q     -> 退出程序")
    print("--------------------------------")

def main():
    mc = connect()
    print_menu()

    while True:
        try:
            cmd = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            cmd = "q"

        if cmd == "q":
            print("Bye.")
            break
        elif cmd == "on":
            power_on(mc)
        elif cmd == "off":
            power_off(mc)
        elif cmd == "home":
            move_home(mc)
        elif cmd == "now":
            try:
                show_current(mc)
            except Exception as exc:
                print(f"[ERR] {exc}")
        elif cmd == "feed":
            execute_feed_path(mc)
        elif cmd in ("feedloop", "feed_loop", "feedauto", "feed-auto"):
            loops = None
            resp = input("[FEED] 输入循环次数（留空或 <=0 表示无限循环）: ").strip()
            if resp:
                try:
                    loops_val = int(resp)
                    if loops_val > 0:
                        loops = loops_val
                    else:
                        loops = None
                except ValueError:
                    print("[FEED] 无法解析循环次数，改为无限循环。")
                    loops = None
            execute_feed_path_auto(mc, loops)
        elif cmd == "btn":
            button_control(mc)
        else:
            print_menu()

if __name__ == "__main__":
    main()
