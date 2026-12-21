# softbank-pepper-base

## Physics checklist

- Scale the 16.34234 kg CAD lower assembly by 29 kg whole-system specification / 28.68124 kg complete URDF. The three-wheel housing ends at KneePitch. [Specifications](https://www.softbankrobotics.com.cn/index_files/pdf/Hardware_Parameters_en.pdf)
- The three native wheel joints are fixed, with no rated wheel actuator or roller joint. Use force-limited planar dynamics with three radial rolling constraints. [Original model](https://github.com/jrl-umi3218/pepper_description/tree/b953b44c39935dc4c9d4cffa15e733850a33e5df/urdf/pepper.urdf)
- 12.339 kg payload, 0.35 m/s, 1 rad/s and 0.3 m/s². [Controller](https://doc.aldebaran.com/2-8/naoqi/motion/control-walk.html)
- Neutral KneePitch attachment; an interposed bracket is inferred. [Geometry](https://github.com/jrl-umi3218/pepper_description/tree/b953b44c39935dc4c9d4cffa15e733850a33e5df/meshes)
