"""regs.py LOG...: each OptiX function's register count, stack and spills (compile log: OPTIX_CACHE_MAXSIZE=0, -v 3)."""
import re, sys
keys = ['register count', 'direct stack size (bytes)', 'direct spills (bytes)', 'continuation stack size (bytes)',
        'continuation spills (bytes)']
for path in sys.argv[1:]:
    txt = open(path, errors='replace').read()
    print(path)
    for m in re.finditer(r'Function properties for (\S+)\n((?:\t[^\n]*\n)+)', txt):
        name = re.sub(r'__0x[0-9a-f]+$', '', m.group(1))
        if not any(s in name for s in ('shade', 'march', 'beams', 'photon', 'medium')): continue
        v = [re.search(re.escape(k) + r'\s*:\s*(\d+)', m.group(2)) for k in keys]
        print(f'  {name:40s} ' + ' '.join(f'{x.group(1) if x else "-":>6s}' for x in v))
