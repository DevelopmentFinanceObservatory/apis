import os
R="/home/user/apis"
def roots():
    r={}
    for d in sorted(os.listdir(f"{R}/src")):
        if os.path.isdir(f"{R}/src/{d}") and not d.startswith((".","__")): r[d]=f"{R}/src/{d}"
    for pk in sorted(os.listdir(f"{R}/packages")):
        sd=f"{R}/packages/{pk}/src"
        if os.path.isdir(sd):
            for d in sorted(os.listdir(sd)):
                if os.path.isdir(f"{sd}/{d}") and not d.startswith((".","__")): r[d]=f"{sd}/{d}"
    return r
