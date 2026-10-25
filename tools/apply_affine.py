import sys
import array

src, corr, dst = sys.argv[1], sys.argv[2], sys.argv[3]
x = array.array('f')
with open(src, 'rb') as f:
    x.fromfile(f, 512 * 2048)
c = array.array('f')
with open(corr, 'rb') as f:
    c.fromfile(f, 2 * 2048)
a = c[:2048]
b = c[2048:]
y = array.array('f', (a[i % 2048] * x[i] + b[i % 2048] for i in range(512 * 2048)))
with open(dst, 'wb') as f:
    y.tofile(f)
