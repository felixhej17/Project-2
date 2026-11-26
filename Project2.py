import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

class BC(object):
    def __init__(self, value):
        self.value = value

class Dirichlet(BC):
    def __init__(self, value):
        BC.__init__(self, value)

class Neumann(BC):
    def __init__(self, value):
        BC.__init__(self, value)

class Robin(BC):
    def __init__(self, value):
        BC.__init__(self, value)

#Skapar numerisk approximation av andraderivatan
#BCleft:randvillkor vid x=0, BCright:randvillkor vid x=L
def FDMd2dx2 (L, BCleft, BCright, N = 1000):
    #Dirichlet + Dirichlet
    if isinstance(BCleft, Dirichlet) and isinstance(BCright, Dirichlet):
        #Skapar själva approximationen enl. definition för approx. av andraderivatan
        dx = L / (N+1)
        grid = np.linspace(dx, L-dx, N)
        main = -2*np.ones(N)
        sub = np.ones(N-1)
        sup = np.ones(N-1)
        #Skapa matrisen A, diagonalen nedanför mittendiagonalen är y_i-1 och ovanför är y_i+1 enligt formeln:
        #y''(x_i) = (y_i-1 - 2y_i + y_i+1) / deltax^2
        A = np.diag(sub, -1) + np.diag(main, 0) + np.diag(sup, 1)

    #Korrigerar för randvillkoren
        BCcorr = np.zeros(N)
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = BCright.value / dx**2

    # Dirichlet + Neumann
    elif isinstance(BCleft, Dirichlet) and isinstance(BCright, Neumann):
        dx = L/N
        grid = np.linspace(dx, L, N)

        main = -2*np.ones(N)
        sub = np.ones(N-1)
        sup = np.ones(N-1)
        #Ändrar sista elementet i undre diagonalen från 1 till 2 ty Neumann
        sub[-1] = 2

        A = np.diag(sub, -1) + np.diag(main, 0) + np.diag(sup, 1)
        #Ta hänsyn till Dirichlet oc Neumann villkoren
        BCcorr = np.zeros(N)
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = 2*BCright.value / dx

    else:
        raise NotImplementedError("Boundary condition not supported")
    #Matrisen som approximerar andraderivatan
    A = A / dx**2
    return dx, grid, A, BCcorr

#2.3
#Testa FDM för funktion som vet exakt lösning, använder y(x) = sin(x)+sin(2x)
L = np.pi
N = 100
#y(0),y(pi)=0, 100 punkter
dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)

def y_exact(x):
    #y=sin(x)+sin(2x)
    return np.sin(x) + np.sin(2*x)
#Derivera två gånger för att få högerledet i diffekv. y''(x)=f(x)
def f(x):
    return -np.sin(x) - 4*np.sin(2*x)
#Löser diffekv. Au = f(x)-BCcorr
RHS = f(grid) - BCcorr
u = np.linalg.solve(A, RHS)
#Beräkna fel och jämför med exakt lösning
error = np.sqrt(np.mean((u- y_exact(grid))**2))
print("dx=", dx)
print("RMS error = ", error)

xx = np.linspace(0, L, N+2)
u_plot = np.concatenate(([0], u, [0]))

plt.plot(xx, u_plot, label="Numerical solution")
plt.plot(xx, y_exact(xx), "--", label = "Exact solution")

plt.xlabel("x")
plt.ylabel("y(x)")
plt.legend()
plt.grid()
plt.show()

#Undersök hur felet förändras när ökar beräkningspunkterna
N_values = [10, 20, 40, 80, 160, 320]
errors = []
dx_values = []

for N in N_values:
    dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
    RHS = f(grid) - BCcorr
    u = np.linalg.solve(A, RHS)
    error = np.sqrt(np.mean((u- y_exact(grid))**2))

    errors.append(error)
    dx_values.append(dx)

plt.loglog(dx_values, errors, "o-", label = "RMS error")
plt.loglog(dx_values, errors[0]*(np.array(dx_values)/dx_values[0])**2, "--", label="Second order")
plt.xlabel("dx")
plt.ylabel("RMS error")
plt.legend()
plt.grid()
plt.show()

#Non homogeneous
#Testa funkar om randvärden inte=0
#Testar för y(0)=1, y(pi)=1+pi
def y_exact_nonhom(x):
    return 1 + x + np.sin(x)
def f_nonhom(x):
    return -np.sin(x)
N=100

dx, grid, A, BCcorr = FDMd2dx2(np.pi, Dirichlet(1), Dirichlet(1+np.pi), N)
RHS = f_nonhom(grid) - BCcorr
u = np.linalg.solve(A, RHS)

error = np.sqrt(np.mean((u - y_exact_nonhom(grid))**2))
print("RMS error, non-homogeneous: ", error)

#3 Se hur mycket en balk böjer sig när belastas av en kraft
#Ligger upplagd på 2 stöd och belastas av en jämnt förelad last och böjs nedåt
#Beror på balkens längd, styvhet, tvärsnittsgeometri och själva belastningen
#M(x)=balkens böjmoment vid positionen x (hur mycket balken utsätts för böjande belastning), u(x)=balkens nedböjning vid posotionen x, (hur långt den förflyttats vertikalt)
#M''(x)=q(x) dvs 2a derivatan av momentet=utbredda lasten
#M(0)=M(L)=0 ty upplagd på stöd i ändarna => inget böjmoment där
#u''(x)=M(x)/(EI), E=youngs elasticitetsmodul, I=tvärsnittets yttröghetsmoment => EI=böjstyvhet
#u(0)=u(L)=0

#3.1 Balkekvationen
#Parametrar (givna från uppgiften)
L=10
E=1.9e11
N=999
q=-50e3
#Skapar rutnät och matris (grid ger beräkningspunkterna längs balken)
#(A ger oss matrisen som approximerar andraderivatan, BCcorr ger oss korrigering för randvillkoren)
#Ty momentet=0 i bägge ändar => blir homogent Dirichletproblem
dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
#Beräknar böjmomentet M(x) mha diff.ekvationen M''(x)=q(x)
#Motsvarar matematiskt: A*M = q - BCcorr
q_values = q*np.ones(N)
RHS_M = q_values - BCcorr
M=np.linalg.solve(A, RHS_M)
#Beräknar yttröghetsmomentet I(x) enl. instruktioner:
I = 1e-3 * (3 - 2*np.cos(12*np.pi*grid/L))
#Beräknar nedböjningen u(x) mha diff.ekvationen
#u''(x)=M(x)/(E*I(x))
f_u = M / (E*I)
RHS_u = f_u - BCcorr
u = np.linalg.solve(A, RHS_u)
#Lägger till randpunkterna för plottning
xx = np.linspace(0, L, N+2)
u_plot = np.concatenate(([0], u, [0]))
#Ritar i millimeter
plt.plot(xx, u_plot*1000, label = "Nedböjning")
plt.xlabel("Position x [m]")
plt.ylabel("Nedböjning [mm]")
plt.title("Nedböjning av balken")
plt.grid()
plt.legend()
plt.show()

#Beräknar nedböjningen i balkens mittpunkt
mid_idx = np.argmin(np.abs(grid - L/2))
print("dx= ", dx)
print("Nedböjning i mitten [m]: ", f"{u[mid_idx]:.8f}")
print("Nedböjning i mitten [mm]: ",f"{u[mid_idx]*1000:.8f}")

#4 Sturm-Liouville
#4.1 Bygg vidare på FDMd2dx2 och skapa en ny funktion FDMSturmLiouville
#p(x)=1 enl. uppgift => ekvationen blir:
#y''(x) - q(x)y(x) = lambda*y(x)
#y(0)=y(L)=0
#Har tidigare approximationen y''(x) = Ay
# => Kan skriva om diff.ekvationen till Ay - q(x)y=lambda*y
#Men q(x) kan ha olika värden i varje beräkningspunkt => skapar matrisen Q så att:
#Ay - Qy = lambda*y, skriver om: 
#(A-Q)y=lambda*y
# => ska skapa matrisen A-Q eftersom y tar ut varandra
#Nedan kod är lösningen till uppgiften, men jag gör den som en kommentar då man senare ändå ska ändra i den


# def FDMSturmLiouville(L, q, N=1000):
#     #Använder FDMd2dx2 för att skapa approx. av andraderivatan
#     #Använder Dirichlet ty Sturm-Liouville har y(0)=y(L)=0
#     dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
#     #Skapar matrisen med q(x) i varje beräkningspunkt
#     Q = np.diag(q(grid))
#     #Sturm-Liouville matrisen
#     T = A - Q
#     #Behöver ej returnera BCcorr ty använder homogena randvillkor och löser ett egenvärdesproblem
#     return dx, grid, T

#4.2 Denna uppgift är optional, jag gör inte den

#4.3 Gör Sturm-Liouville lösare för u'' = lambda*u
#Med villkoren u(0)=0 ch u'(1)=0
#Dvs Dirichlet vid vänster ändpunkt och Neumann vid höger
#q(x) är alltså=0 så att från 4.1 blir T=A
#Ändrar i funktionen från 4.1 så kan ta emot olika randvillkor
def FDMSturmLiouville(L, q, N=1000, BCleft=Dirichlet(0), BCright=Dirichlet(0)):
    dx, grid, A, BCcorr = FDMd2dx2(L, BCleft, BCright, N)
    Q = np.diag(q(grid))
    T=A-Q
    return dx, grid, T
#Anropar funktionen med L=1, q(x)=0 och randvillkoren enl. uppgiften
L=1
N=1000
def q_zero(x):
    return np.zeros_like(x)
dx, grid, T = FDMSturmLiouville(L, q_zero, N, Dirichlet(0), Neumann(0))
#Redan gjort Neumann condition i 2.2 med sub[-1]=2 i FDMd2dx2
#Kontrollerar fungerar
#Beräkna egenvärden och egenvektorer
E, V = sp.linalg.eig(T)
#Sortera efter minsta absolutbelopp enl. uppgift
ind = np.argsort(np.abs(E))
E = E[ind]
V=V[:, ind]
print("De 3 första egenvärdena: ")
print(E[:3])

#4.4 Lös diff.ekvationen analytiskt och se om eg.värdena är nära våra
