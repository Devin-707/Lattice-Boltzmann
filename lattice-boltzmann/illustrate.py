import numpy as np
from matplotlib import pyplot

plot_every = 100

def distance(x1,y1,x2,y2):
    return np.sqrt((x2-x1)**2 +(y2-y1)**2)

def main():
    nx = 400
    ny = 100
    tau = 0.53
    nt = 30000

    # Lattice sppeds and weights
    nl = 9
    cxs = np.array([0,0,1,1,1,0,-1,-1,-1])
    cys = np.array([0,1,1,0,-1,-1,-1,0,1])
    weights = np.array([4/9,1/9,1/36,1/9,1/36,1/9,1/36,1/9,1/36])

    # Initial Conditions

    F = np.ones([ny,nx,nl]) + 0.01 * np.random.randn(ny,nx,nl)
    F[:,:,3] = 2.3

    cylinder = np.full((ny,nx), False)

    for x in range(0,ny):
        for y in range(0,nx):
            if (distance(nx//4,ny//2,y,x) < 13):
                cylinder[x][y] = True

    # Main Loop
    for it in range(nt):
        print(it)

        F[:,-1, [6,7,8]] = F[:,-2, [6,7,8]]
        F[:,0, [2,3,4]] = F[:,1, [2,3,4]]

        for i, cx, cy in zip(range(nl), cxs, cys):
            F[:,:,i] = np.roll(F[:,:,i], cx, axis = 1)
            F[:,:,i] = np.roll(F[:,:,i], cy, axis = 0)

        boundary_F = F[cylinder,:]
        boundary_F = boundary_F[:, [0,5,6,7,8,1,2,3,4]]

        # Fluid Variables
        rho = np.sum(F,2)
        ux = np.sum(F * cxs, 2)/ rho
        uy = np.sum(F * cys, 2)/ rho

        F[cylinder, :] = boundary_F
        ux[cylinder] = 0
        uy[cylinder] = 0

        # Collision
        frqcy = np.zeros(F.shape)
        for i, cx, cy, w in zip(range(nl), cxs, cys, weights):
            frqcy[:,:, i] = rho * w * (1+3*(cx*ux + cy*uy) + 9*(cx*ux + cy*uy)**2 / 2-3 * (ux**2 + uy**2)/2)

        F = F + -(1/tau) * (F-frqcy)

        if (it % plot_every == 0):
            dfydx = ux[2:, 1:-1] - ux[0:-2, 1:-1]
            dfydy = uy[1:-1, 2:] - uy[1:-1, 0:-2]
            curl = dfydx - dfydy

            pyplot.imshow(np.sqrt(ux**2 + uy**2))
            pyplot.imshow(curl,cmap = "bwr")
            pyplot.pause(0.01)
            pyplot.cla()


if __name__ == "__main__":
    main()

