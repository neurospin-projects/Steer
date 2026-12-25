### Individual modalities, one encoder of 40 dimensions, 5 and 10 % labels
| task | shared, vision side | shared, text side | vision | text | joint, vision side | joint, text side | untrained vision | untrained text | raw vision | raw text | preferred | margin over the second (95 % interval) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| happy | 61.9 | 63.9 | 61.7 | 62.3 | 62.5 | 63.4 | 62.3 | 57.6 | 63.0 | 60.8 | none | shared, text side - text: +1.6 (+0.5, +2.7) |
| sad | 57.1 | 58.9 | 56.6 | 59.1 | 56.0 | 59.5 | 56.5 | 55.6 | 56.9 | 57.4 | none | text - shared, text side: +0.2 (-0.9, +1.3) |
| anger | 55.3 | 61.1 | 53.0 | 59.6 | 53.0 | 61.3 | 54.2 | 55.5 | 53.7 | 57.6 | shared, text side | shared, text side - text: +1.5 (+0.1, +2.8) |
| disgust | 60.4 | 69.2 | 53.7 | 69.8 | 56.1 | 70.4 | 55.3 | 64.3 | 54.9 | 67.8 | none | text - shared, text side: +0.6 (-0.4, +1.7) |
| fear | 52.3 | 58.5 | 51.6 | 58.3 | 51.4 | 58.8 | 50.6 | 56.1 | 50.1 | 54.9 | none | shared, text side - text: +0.2 (-1.5, +1.9) |
| surprise | 51.2 | 58.8 | 48.6 | 60.3 | 51.1 | 59.7 | 50.0 | 57.4 | 50.6 | 57.2 | text | text - shared, text side: +1.5 (+0.0, +3.0) |
| sentiment | 59.8 | 68.0 | 55.8 | 68.5 | 57.5 | 69.1 | 56.6 | 61.9 | 57.1 | 68.4 | none | text - shared, text side: +0.5 (-0.5, +1.6) |
| **mean** | 56.9 | 62.6 | 54.4 | 62.6 | 55.4 | 63.2 | 55.1 | 58.4 | 55.2 | 60.6 | | |

Different preferred specialists: ['shared, text side', 'text'] -> competing tasks: **yes**

### Matched multimodal, both encoders, 80 dimensions, 5 and 10 % labels
| task | shared | vision | text | joint | vision + text | untrained | raw | preferred | margin over the second (95 % interval) |
|---|---|---|---|---|---|---|---|---|---|
| happy | 65.4 | 62.9 | 65.9 | 66.5 | 65.0 | 63.4 | 66.3 | none | text - shared: +0.6 (-0.8, +1.9) |
| sad | 59.3 | 58.1 | 60.3 | 60.8 | 60.6 | 57.9 | 59.7 | none | text - shared: +1.0 (-0.2, +2.3) |
| anger | 57.8 | 54.6 | 58.9 | 58.1 | 57.7 | 55.7 | 56.6 | none | text - shared: +1.1 (-1.0, +3.1) |
| disgust | 67.9 | 61.8 | 69.0 | 68.3 | 68.2 | 63.1 | 66.7 | none | text - shared: +1.1 (-0.5, +2.6) |
| fear | 54.6 | 54.2 | 55.6 | 56.4 | 55.8 | 53.4 | 54.2 | none | text - shared: +0.9 (-0.7, +2.7) |
| surprise | 56.1 | 53.3 | 57.1 | 57.7 | 56.7 | 55.1 | 55.7 | none | text - shared: +1.0 (-0.6, +2.5) |
| sentiment | 67.0 | 61.7 | 68.2 | 68.3 | 67.7 | 62.1 | 68.8 | text | text - shared: +1.2 (+0.1, +2.3) |
| **mean** | 61.2 | 58.1 | 62.1 | 62.3 | 61.7 | 58.7 | 61.1 | | |

Different preferred specialists: ['text'] -> competing tasks: **no**

### Direct comparisons, 5 and 10 % labels
| difference | happy | sad | anger | disgust | fear | surprise | sentiment | mean |
|---|---|---|---|---|---|---|---|---|
| vision encoder: vision - shared | -0.2 (-2.2, +1.7) | -0.5 (-2.1, +1.2) | -2.3 (-4.6, -0.1) | -6.6 (-9.4, -4.1) | -0.7 (-2.5, +1.3) | -2.6 (-4.5, -0.7) | -4.1 (-5.8, -2.2) | -2.4 (-3.6, -1.4) |
| text encoder: text - shared | -1.6 (-2.7, -0.5) | +0.2 (-0.9, +1.3) | -1.5 (-2.8, -0.1) | +0.6 (-0.4, +1.7) | -0.2 (-1.9, +1.5) | +1.5 (+0.0, +3.0) | +0.5 (-0.5, +1.6) | -0.1 (-0.7, +0.5) |
| multimodal: (vision + text) - shared | -0.3 (-1.7, +1.0) | +1.3 (+0.0, +2.6) | -0.1 (-1.9, +1.6) | +0.3 (-1.3, +1.8) | +1.2 (-0.5, +3.0) | +0.6 (-1.0, +2.2) | +0.7 (-0.4, +1.9) | +0.5 (-0.2, +1.2) |
| multimodal: (vision + text) - joint | -1.5 (-2.6, -0.5) | -0.2 (-1.4, +0.8) | -0.4 (-1.7, +0.9) | -0.1 (-1.0, +0.8) | -0.5 (-2.0, +0.9) | -1.0 (-2.2, +0.2) | -0.6 (-1.4, +0.2) | -0.6 (-1.1, -0.2) |
| multimodal: shared - joint | -1.2 (-2.5, -0.1) | -1.5 (-2.7, -0.3) | -0.3 (-2.1, +1.6) | -0.4 (-1.7, +0.9) | -1.8 (-3.3, -0.1) | -1.6 (-3.1, -0.2) | -1.3 (-2.3, -0.4) | -1.2 (-1.8, -0.6) |
| adding vision: (vision + text) - text encoder alone | +2.7 (+1.0, +4.3) | +1.5 (+0.2, +2.7) | -1.8 (-3.4, -0.2) | -1.6 (-2.5, -0.8) | -2.4 (-3.9, -0.9) | -3.7 (-5.1, -2.0) | -0.8 (-1.7, -0.0) | -0.9 (-1.5, -0.2) |

### Individual modalities, one encoder of 40 dimensions, 100 % labels
| task | shared, vision side | shared, text side | vision | text | joint, vision side | joint, text side | untrained vision | untrained text | raw vision | raw text | preferred | margin over the second (95 % interval) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| happy | 63.0 | 64.3 | 65.6 | 64.7 | 64.7 | 65.8 | 65.2 | 59.2 | 65.6 | 64.2 | none | vision - text: +0.9 (-2.1, +3.9) |
| sad | 58.7 | 61.3 | 59.8 | 61.8 | 59.6 | 61.9 | 60.2 | 57.2 | 58.9 | 60.7 | none | text - shared, text side: +0.5 (-1.2, +2.1) |
| anger | 58.5 | 64.3 | 54.7 | 65.2 | 54.6 | 64.8 | 58.2 | 60.1 | 57.3 | 64.8 | none | text - shared, text side: +0.9 (-0.9, +2.8) |
| disgust | 61.8 | 70.5 | 58.0 | 71.9 | 58.4 | 72.6 | 59.6 | 67.0 | 60.0 | 71.4 | text | text - shared, text side: +1.5 (+0.0, +2.9) |
| fear | 54.6 | 60.9 | 53.3 | 62.1 | 55.6 | 62.5 | 52.5 | 58.1 | 49.7 | 59.8 | none | text - shared, text side: +1.2 (-1.0, +3.4) |
| surprise | 52.3 | 62.0 | 51.7 | 62.5 | 54.8 | 61.0 | 55.1 | 61.6 | 52.9 | 61.2 | none | text - shared, text side: +0.5 (-1.8, +2.8) |
| sentiment | 60.9 | 69.2 | 58.7 | 70.4 | 58.8 | 70.4 | 58.6 | 63.1 | 59.6 | 71.9 | none | text - shared, text side: +1.1 (-0.3, +2.5) |
| **mean** | 58.6 | 64.6 | 57.4 | 65.5 | 58.1 | 65.6 | 58.5 | 60.9 | 57.7 | 64.9 | | |

Different preferred specialists: ['text'] -> competing tasks: **no**

### Matched multimodal, both encoders, 80 dimensions, 100 % labels
| task | shared | vision | text | joint | vision + text | untrained | raw | preferred | margin over the second (95 % interval) |
|---|---|---|---|---|---|---|---|---|---|
| happy | 67.7 | 67.6 | 69.5 | 69.2 | 69.1 | 67.9 | 69.0 | none | text - shared: +1.7 (-0.2, +3.6) |
| sad | 62.0 | 62.2 | 65.0 | 64.3 | 64.6 | 62.6 | 64.2 | text | text - vision: +2.8 (+1.0, +4.7) |
| anger | 61.8 | 60.0 | 65.4 | 62.8 | 64.6 | 61.4 | 65.0 | text | text - shared: +3.6 (+0.8, +6.2) |
| disgust | 70.7 | 68.4 | 71.6 | 71.1 | 70.7 | 67.9 | 70.9 | none | text - shared: +0.8 (-1.3, +3.1) |
| fear | 60.5 | 59.9 | 60.9 | 62.7 | 60.9 | 58.8 | 59.0 | none | text - shared: +0.4 (-2.8, +3.5) |
| surprise | 62.8 | 59.7 | 63.1 | 63.6 | 62.5 | 61.4 | 61.2 | none | text - shared: +0.3 (-2.2, +2.8) |
| sentiment | 68.9 | 65.1 | 71.0 | 70.4 | 70.4 | 65.3 | 72.0 | text | text - shared: +2.0 (+0.6, +3.4) |
| **mean** | 64.9 | 63.3 | 66.6 | 66.3 | 66.1 | 63.6 | 65.9 | | |

Different preferred specialists: ['text'] -> competing tasks: **no**

### Direct comparisons, 100 % labels
| difference | happy | sad | anger | disgust | fear | surprise | sentiment | mean |
|---|---|---|---|---|---|---|---|---|
| vision encoder: vision - shared | +2.6 (-0.2, +5.4) | +1.1 (-1.3, +3.7) | -3.9 (-8.1, +0.2) | -3.8 (-8.1, +0.7) | -1.3 (-5.2, +3.0) | -0.6 (-4.6, +3.4) | -2.3 (-5.0, +0.4) | -1.2 (-2.9, +0.6) |
| text encoder: text - shared | +0.3 (-1.2, +1.9) | +0.5 (-1.2, +2.1) | +0.9 (-0.9, +2.8) | +1.5 (+0.0, +2.9) | +1.2 (-1.0, +3.4) | +0.5 (-1.8, +2.8) | +1.1 (-0.3, +2.5) | +0.9 (+0.1, +1.7) |
| multimodal: (vision + text) - shared | +1.3 (-0.6, +3.2) | +2.7 (+0.8, +4.6) | +2.8 (+0.2, +5.4) | -0.0 (-2.0, +2.1) | +0.4 (-2.5, +3.5) | -0.3 (-2.7, +2.2) | +1.5 (+0.1, +2.9) | +1.2 (+0.2, +2.2) * |
| multimodal: (vision + text) - joint | -0.1 (-1.7, +1.5) | +0.3 (-1.3, +1.9) | +1.8 (-0.4, +4.0) | -0.3 (-1.6, +1.0) | -1.8 (-3.9, +0.4) | -1.1 (-3.1, +0.9) | -0.0 (-1.3, +1.3) | -0.2 (-1.0, +0.6) |
| multimodal: shared - joint | -1.5 (-3.5, +0.4) | -2.3 (-4.2, -0.6) | -1.0 (-3.6, +1.7) | -0.3 (-2.1, +1.4) | -2.2 (-5.0, +0.4) | -0.8 (-3.2, +1.6) | -1.5 (-2.9, +0.0) | -1.4 (-2.3, -0.5) |
| adding vision: (vision + text) - text encoder alone | +4.4 (+2.5, +6.4) | +2.8 (+1.0, +4.8) | -0.6 (-2.7, +1.4) | -1.2 (-2.5, +0.0) | -1.2 (-3.2, +0.7) | +0.0 (-2.2, +2.1) | +0.1 (-1.0, +1.1) | +0.6 (-0.1, +1.4) |
