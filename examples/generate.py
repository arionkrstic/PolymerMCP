"""Analytic reference, r1=2 and r2=1/2. No numerical solver or production imports."""

from math import sqrt


def example() -> str:
    # With M1/M10 = (M2/M20)^2, the residual total fixes the positive root.
    out = ["run_id,group,m1_id,m2_id,conditions,f0,X,F,dF"]
    for i, f in enumerate((0.1, 0.3, 0.5, 0.7, 0.9), start=1):
        for x in (0.1, 0.4, 0.7):
            z = 2 * (1 - x) / (1 - f + sqrt((1 - f) ** 2 + 4 * f * (1 - x)))
            out.append(f"run{i},g{i},A,B,standard,{f},{x},{f * (1 - z * z) / x:.14g},0.01")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(example(), end="")
