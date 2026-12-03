"""Common ROS parameter, stamp and observation contracts."""

import math
import signal
import threading

from rcl_interfaces.msg import ParameterDescriptor

from python_sim.dynamics.diff_drive_2nd_order import State

_stop_requested = threading.Event()


def init_ros():
    """Let the executor finish a callback before destroying its ROS context."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    _stop_requested.clear()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: _stop_requested.set())


def parameter(node, name, default, description):
    return node.declare_parameter(
        name, default, ParameterDescriptor(description=description, read_only=True)
    ).value


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def odom_state(message):
    if message.header.frame_id != "world":
        raise ValueError("Odometry must be expressed in the shared world frame")
    p, q, twist = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist
    norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if not math.isfinite(norm) or abs(norm - 1) > 1e-3:
        raise ValueError("Odometry quaternion must be normalized")
    theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return State(p.x, p.y, theta, twist.linear.x, twist.angular.z)


def spin_node(node):
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.impl.implementation_singleton import rclpy_implementation

    executor = SingleThreadedExecutor(context=node.context)
    executor.add_node(node)
    try:
        while rclpy.ok(context=node.context) and not _stop_requested.is_set():
            executor.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except rclpy_implementation.RCLError:
        # Humble's SIGINT handler can invalidate the context during a publish.
        # Preserve operational errors; only an already-shutdown context is benign.
        if rclpy.ok(context=node.context):
            raise
    finally:
        executor.shutdown()
        executor.remove_node(node)
        node.destroy_node()
        if rclpy.ok(context=node.context):
            rclpy.shutdown(uninstall_handlers=False)
