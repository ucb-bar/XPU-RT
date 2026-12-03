"""Generate the straight-line (scalar-variable) 6x6 SPD solve of gmpc_model.h (fo_trunk_solve_s): the Adreno compiler
keeps arrays in private memory even with constant indices, named scalars stay in registers."""
import sys

def gen():
    L = []
    L.append("INL void fo_trunk_solve_s(const PRIV V *I, const PRIV V *p, PRIV V *a)\n{")
    def src(i, j):   # element (i, j), i >= j, of the 6x6 matrix from the packed (A, B, C) layout
        if i < 3:
            return f"I[{[0,1,2][i] if i == j else {(0,1):3,(0,2):4,(1,2):5}[(min(i,j),max(i,j))]}]"
        if j < 3:
            return f"I[{6 + 3 * j + (i - 3)}]"
        ii, jj = i - 3, j - 3
        return f"I[{15 + (ii if ii == jj else {(0,1):3,(0,2):4,(1,2):5}[(min(ii,jj),max(ii,jj))])}]"
    for i in range(6):
        for j in range(i + 1):
            L.append(f"    V m{i}{j} = {src(i, j)};")
    for j in range(6):
        d = f"m{j}{j}" + "".join(f" - m{j}{k} * m{j}{k}" for k in range(j))
        L.append(f"    V d{j} = VS(1) / VSQRT({d});")
        for i in range(j + 1, 6):
            x = f"m{i}{j}" + "".join(f" - m{i}{k} * m{j}{k}" for k in range(j))
            L.append(f"    m{i}{j} = ({x}) * d{j};")
    for i in range(6):
        x = f"-p[{i}]" + "".join(f" - m{i}{k} * y{k}" for k in range(i))
        L.append(f"    V y{i} = ({x}) * d{i};")
    for i in range(5, -1, -1):
        x = f"y{i}" + "".join(f" - m{k}{i} * a{k}" for k in range(i + 1, 6))
        L.append(f"    V a{i} = ({x}) * d{i};")
    L.append("    " + " ".join(f"a[{i}] = a{i};" for i in range(6)))
    L.append("}")
    return "\n".join(L)

if __name__ == "__main__":
    print(gen())
