# Training results

train windows: 1070  test windows: 268

| arm | frac | mean acc | std acc | params |
|---|---|---|---|---|
| raw | 0.10 | 0.856 | 0.033 | 70432 |
| raw | 0.25 | 0.930 | 0.011 | 70432 |
| raw | 0.50 | 0.959 | 0.000 | 70432 |
| raw | 1.00 | 0.968 | 0.002 | 70432 |
| fftmag | 0.10 | 0.736 | 0.011 | 69865 |
| fftmag | 0.25 | 0.800 | 0.012 | 69865 |
| fftmag | 0.50 | 0.815 | 0.023 | 69865 |
| fftmag | 1.00 | 0.861 | 0.009 | 69865 |
| fftcplx | 0.10 | 0.679 | 0.031 | 69592 |
| fftcplx | 0.25 | 0.795 | 0.008 | 69592 |
| fftcplx | 0.50 | 0.882 | 0.008 | 69592 |
| fftcplx | 1.00 | 0.912 | 0.012 | 69592 |
| fused | 0.10 | 0.879 | 0.022 | 70024 |
| fused | 0.25 | 0.935 | 0.012 | 70024 |
| fused | 0.50 | 0.955 | 0.008 | 70024 |
| fused | 1.00 | 0.974 | 0.005 | 70024 |

best single run: arm=fused frac=1.0 seed=1 acc=0.978

confusion matrix (best run), rows=true cols=pred ['swipe_left', 'swipe_right', 'swipe_up', 'swipe_down', 'none']:

```
[31, 0, 2, 0, 1]
[0, 34, 0, 0, 0]
[0, 1, 33, 0, 0]
[0, 1, 0, 33, 0]
[0, 1, 0, 0, 131]
```
