import os
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty

from evdev import InputDevice, ecodes, list_devices

PRESENTER_DEVICE = "/dev/input/by-id/usb-Wireless_Present_Wireless_Present-event-kbd"


def _find_keyboards(exclude_paths=()):
    exclude = {os.path.realpath(p) for p in exclude_paths}
    keyboards = []
    for path in list_devices():
        if os.path.realpath(path) in exclude:
            continue
        dev = InputDevice(path)
        keys = dev.capabilities().get(ecodes.EV_KEY, [])
        if ecodes.KEY_LEFTBRACE in keys and ecodes.KEY_A in keys:
            keyboards.append(dev)
        else:
            dev.close()
    return keyboards


def _watch_presenter(device, b_press_pub, b_release_pub, stop_event):
    try:
        for event in device.read_loop():
            if stop_event.is_set():
                break
            if event.type != ecodes.EV_KEY:
                continue
            if event.code == ecodes.KEY_B:
                if event.value == 1:
                    b_press_pub.publish(Empty())
                elif event.value == 0:
                    b_release_pub.publish(Empty())
    except Exception:
        pass


def _watch_keyboard(device, lb_pub, n_pub, stop_event):
    try:
        for event in device.read_loop():
            if stop_event.is_set():
                break
            if event.type != ecodes.EV_KEY:
                continue
            if event.code == ecodes.KEY_LEFTBRACE and event.value == 1:
                lb_pub.publish(Empty())
            elif event.code == ecodes.KEY_N and event.value == 1:
                n_pub.publish(Empty())
    except Exception:
        pass


def main():
    rclpy.init()
    node = Node("key_manager")
    b_press_pub = node.create_publisher(Empty, "/key/b/press", 10)
    b_release_pub = node.create_publisher(Empty, "/key/b/release", 10)
    lb_pub = node.create_publisher(Empty, "/key/leftbrace", 10)
    n_pub = node.create_publisher(Empty, "/key/n", 10)

    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    presenter = InputDevice(PRESENTER_DEVICE)
    keyboards = _find_keyboards(exclude_paths=[PRESENTER_DEVICE])
    if not keyboards:
        raise RuntimeError("key_manager: no keyboard found")
    presenter.grab()
    print(f"key_manager: grabbed {PRESENTER_DEVICE}")
    for kbd in keyboards:
        print(f"key_manager: listening {kbd.path} ({kbd.name})")
    print("  B press/release → /key/b/press, /key/b/release")
    print("  [ press         → /key/leftbrace  (starts calibration; auto-stops after --calib-duration seconds)")
    print("  N press         → /key/n          (switch session folders from test_NN to NN)")

    stop_event = threading.Event()
    threads = [threading.Thread(target=_watch_presenter, args=(presenter, b_press_pub, b_release_pub, stop_event), daemon=True)]
    threads += [threading.Thread(target=_watch_keyboard, args=(kbd, lb_pub, n_pub, stop_event), daemon=True) for kbd in keyboards]
    for t in threads:
        t.start()

    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        presenter.ungrab()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
