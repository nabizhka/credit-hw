# Recovery at Treasury (MF731 HW 14)

Hazard-rate model, deterministic r and gamma, price at t given tau > t.

RT price: p1RT(t,T) = (1 - delta) p0(t,T) + delta p1(t,T).
RF - RT = (1 - delta) int_t^T gamma(s) e^{-int_t^s (r+gamma)} (1 - e^{-int_s^T r}) ds >= 0 when r >= 0.

```bash
pip install -r requirements.txt   # numpy, scipy, matplotlib
python main.py                    # asserts the checks, writes generated/ and figures/
```
