# KG-ROB-042 The Tianji M6S wrist can overlap itself

The official model limits joints 6 and 7 separately. When joint 6 is near ±60° and joint 7 is beyond 1.1 rad, the shells of links 5 and 7 overlap by up to 8.6 mm.

**Workaround.** Plan without |joint 6| > 0.9 rad together with |joint 7| > 1.1 rad.
