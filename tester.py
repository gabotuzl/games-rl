import numpy as np

grid = np.array(((1, 1, 1), (2, 1, 2), (0, 1, 2)))
grid2 = np.array((1, 1, 1, 2, 1, 2, 0, 1, 2))

if any(grid2) == 0:
    print('there is a zero')
elif np.all(grid) == 0:
    print("second zero lol")