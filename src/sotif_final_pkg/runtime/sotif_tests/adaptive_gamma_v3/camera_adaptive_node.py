#!/usr/bin/env python3
"""SOTIF filtered camera -> AdaptiveGamma + LAB CLAHE -> isolated YOLO topic.
Original image headers (including timestamps) are preserved. No control output.
"""
import argparse,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from effects_adaptive import AdaptiveGamma

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='/sotif/camera/image_raw')
    p.add_argument('--output',default='/sotif/adaptive_gamma/enhanced_image_raw')
    a=p.parse_args()
    if a.input==a.output:p.error('Input and output must differ')
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,HistoryPolicy,ReliabilityPolicy,DurabilityPolicy
    from sensor_msgs.msg import Image
    qos=QoSProfile(depth=1,history=HistoryPolicy.KEEP_LAST,
                   reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.VOLATILE)
    class NodeAdaptive(Node):
        def __init__(self):
            super().__init__('sotif_adaptive_gamma_v3')
            self.bridge=CvBridge();self.fx=AdaptiveGamma()
            self.sub=self.create_subscription(Image,a.input,self.callback,qos)
            self.pub=self.create_publisher(Image,a.output,qos)
            self.create_timer(5.0,self.report)
            self.total_in=self.total_out=self.total_errors=0
            self.sample_gamma=[];self.sample_p50=[];self.sample_ms=[]
            self.logger=self.get_logger()
            self.logger.info('ADAPTIVE_GAMMA_V3 active input=%s output=%s ROI=lower_center gamma=1.0..1.8 clahe=2.0'%(a.input,a.output))
        def callback(self,msg):
            t=time.monotonic();self.total_in+=1
            try:
                frame=self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
                enhanced=self.fx.enhance(frame)
                out=self.bridge.cv2_to_imgmsg(enhanced,encoding='bgr8')
                out.header=msg.header
                self.pub.publish(out);self.total_out+=1
                self.sample_gamma.append(self.fx.gamma);self.sample_p50.append(self.fx.last_p50)
                self.sample_ms.append((time.monotonic()-t)*1000)
            except Exception as exc:
                self.total_errors+=1
                if self.total_errors<=5:self.logger.error('ADAPTIVE_ERROR '+repr(exc))
        def report(self):
            if self.sample_gamma:
                from statistics import mean
                self.logger.info('ADAPTIVE_METRIC n=%d gamma_mean=%.3f gamma_min=%.3f gamma_max=%.3f p50_mean=%.1f process_ms=%.2f total_in=%d total_out=%d errors=%d'%(
                    len(self.sample_gamma),mean(self.sample_gamma),min(self.sample_gamma),max(self.sample_gamma),
                    mean(self.sample_p50),mean(self.sample_ms),self.total_in,self.total_out,self.total_errors))
                self.sample_gamma.clear();self.sample_p50.clear();self.sample_ms.clear()
    rclpy.init();node=NodeAdaptive()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
