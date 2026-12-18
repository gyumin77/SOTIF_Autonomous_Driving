"""Exercise the V4.7 actuator watchdog over ROS without a Gazebo actuator remap."""
import json
import time

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from command_watchdog import CommandWatchdog, DriveCommand, PathLease


class GuardedSender(Node):
    def __init__(self):
        super().__init__('sotif_guarded_sender_bench')
        self.guard = CommandWatchdog()
        self.output = self.create_publisher(Twist, '/sotif/v47/bench/cmd_vel', 10)
        self.create_subscription(String, '/sotif/v47/bench/request', self.on_request, 10)
        self.create_timer(0.025, self.send)

    def on_request(self, msg):
        now = time.monotonic()
        try:
            data = json.loads(msg.data)
            if data['mode'] == 'LOST':
                self.guard.invalidate()
                self.send()
                return
            if data['mode'] not in ('NORMAL', 'TRACKING'):
                raise ValueError('unsupported mode')
            lease = PathLease(**data['path'])
            command = DriveCommand(**data['command'])
            if type(lease.sequence) is not int or type(command.path_sequence) is not int:
                raise ValueError('invalid sequence')
            if (self.guard.path != lease and not self.guard.offer_path(lease, now)
                    or not self.guard.offer_command(command, now)):
                self.guard.invalidate()
                self.send()
        except (ValueError, TypeError, KeyError):
            self.guard.invalidate()
            self.send()

    def send(self):
        velocity = Twist()
        velocity.linear.x, velocity.angular.z = self.guard.output(time.monotonic())
        self.output.publish(velocity)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = GuardedSender()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.guard.invalidate()
            node.send()
            rclpy.shutdown()
        node.destroy_node()


if __name__ == '__main__':
    main()
