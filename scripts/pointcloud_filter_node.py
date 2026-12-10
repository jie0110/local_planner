#!/usr/bin/env python3
# pointcloud_filter_node.py

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener, TransformException


def quaternion_to_rotation(q):
    """四元数 -> 3x3 旋转矩阵"""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class PointCloudFilterNode(Node):
    def __init__(self):
        super().__init__('pointcloud_filter_node')

        # ---- 参数 ----
        self.declare_parameter('x_min', -10.0)
        self.declare_parameter('x_max', 10.0)
        self.declare_parameter('y_min', -10.0)
        self.declare_parameter('y_max', 10.0)
        self.declare_parameter('z_min', 0.0)
        self.declare_parameter('z_max', 5.0)
        self.declare_parameter('target_frame', 'world')
        # /lio/cloud_base 的点云默认在 base 系下；
        # 若消息 header.frame_id 为空则回退到该参数
        self.declare_parameter('base_frame', 'base_link')

        self.x_min = self.get_parameter('x_min').value
        self.x_max = self.get_parameter('x_max').value
        self.y_min = self.get_parameter('y_min').value
        self.y_max = self.get_parameter('y_max').value
        self.z_min = self.get_parameter('z_min').value
        self.z_max = self.get_parameter('z_max').value
        self.target_frame = self.get_parameter('target_frame').value
        self.base_frame = self.get_parameter('base_frame').value

        # ---- TF ----
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- 订阅 / 发布 ----
        self.sub = self.create_subscription(
            PointCloud2, '/lio/cloud_base', self.cloud_callback, 10)
        self.pub_filtered = self.create_publisher(
            PointCloud2, '/lio/cloud_base/filtered', 10)
        self.pub_world = self.create_publisher(
            PointCloud2, '/lio/cloud_base/filtered_world', 10)

        self.get_logger().info(
            f'PointCloud filter node started. '
            f'X[{self.x_min},{self.x_max}] '
            f'Y[{self.y_min},{self.y_max}] '
            f'Z[{self.z_min},{self.z_max}] -> {self.target_frame}')

    # ------------------------------------------------------------------
    def cloud_callback(self, msg: PointCloud2):
        # 1. PointCloud2 -> numpy 结构化数组（保留所有字段，含 intensity 等）
        #    skip_nans=True 会剔除 NaN / Inf 点
        try:
            pts = point_cloud2.read_points(msg, field_names=None, skip_nans=True)
        except Exception as e:  # 字段异常点云
            self.get_logger().warn(f'Failed to read points: {e}',
                                   throttle_duration_sec=2.0)
            return

        if pts.size == 0:
            return

        # 2. X / Y / Z 三轴过滤（一次掩码完成）
        mask = (
            (pts['x'] >= self.x_min) & (pts['x'] <= self.x_max) &
            (pts['y'] >= self.y_min) & (pts['y'] <= self.y_max) &
            (pts['z'] >= self.z_min) & (pts['z'] <= self.z_max)
        )
        pts = pts[mask]
        if pts.size == 0:
            return

        # 3. 发布原始坐标系下的滤波结果
        filtered_msg = point_cloud2.create_cloud(msg.header, msg.fields, pts)
        self.pub_filtered.publish(filtered_msg)

        # 4. TF 变换到 world 系并发布
        src_frame = msg.header.frame_id if msg.header.frame_id else self.base_frame
        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame, src_frame, msg.header.stamp,
                timeout=Duration(seconds=0.1))
        except TransformException as ex:
            self.get_logger().warn(
                f'Could not transform {src_frame} -> {self.target_frame}: {ex}',
                throttle_duration_sec=2.0)
            return

        R = quaternion_to_rotation(tf.transform.rotation)
        t = np.array([tf.transform.translation.x,
                      tf.transform.translation.y,
                      tf.transform.translation.z], dtype=np.float64)

        xyz = np.stack([pts['x'], pts['y'], pts['z']], axis=-1).astype(np.float64)
        xyz_world = xyz @ R.T + t  # (N,3)

        pts_world = pts.copy()
        pts_world['x'] = xyz_world[:, 0]
        pts_world['y'] = xyz_world[:, 1]
        pts_world['z'] = xyz_world[:, 2]

        world_msg = point_cloud2.create_cloud(msg.header, msg.fields, pts_world)
        world_msg.header.frame_id = self.target_frame  # 关键：改成 world
        self.pub_world.publish(world_msg)


def main(args=None):
    rclpy.init(args=args)
    node = PointCloudFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()