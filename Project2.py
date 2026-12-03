import numpy as np
import scipy as sp
import scipy.linalg
import scipy.sparse as sparse
import scipy.sparse.linalg as spalg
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
        A = sparse.diags(sub, -1) + sparse.diags(main, 0) + sparse.diags(sup, 1)
        A = A.tocsr()
        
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

        A = sparse.diags(sub, -1) + sparse.diags(main, 0) + sparse.diags(sup, 1)
        A = A.tocsr()
        #Ta hänsyn till Dirichlet oc Neumann villkoren
        BCcorr = np.zeros(N)
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = 2*BCright.value / dx

    else:
        raise NotImplementedError("Boundary condition not supported")
    # Matrisen som approximerar andraderivatan
    A = A / dx**2
    return dx, grid, A, BCcorr

#2.3
def f23():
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
    u = spalg.spsolve(A, RHS)
    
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
        u = spalg.spsolve(A, RHS)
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
    u = spalg.spsolve(A, RHS)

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
def f31():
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
    M=spalg.spsolve(A, RHS_M)
    #Beräknar yttröghetsmomentet I(x) enl. instruktioner:
    I = 1e-3 * (3 - 2*np.cos(12*np.pi*grid/L))
    #Beräknar nedböjningen u(x) mha diff.ekvationen
    #u''(x)=M(x)/(E*I(x))
    f_u = M / (E*I)
    RHS_u = f_u - BCcorr
    u = spalg.spsolve(A, RHS_u)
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

def f41():
    def FDMSturmLiouville(L, q, N=1000):
        #Använder FDMd2dx2 för att skapa approx. av andraderivatan
        #Använder Dirichlet ty Sturm-Liouville har y(0)=y(L)=0
        dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
        #Skapar matrisen med q(x) i varje beräkningspunkt
        Q = np.diag(q(grid))
        #Sturm-Liouville matrisen
        T = A - Q
        #Behöver ej returnera BCcorr ty använder homogena randvillkor och löser ett egenvärdesproblem
        return dx, grid, T

#4.2 Denna uppgift är optional, jag gör inte den

def f42():
    pass

#4.3 Gör Sturm-Liouville lösare för u'' = lambda*u
#Med villkoren u(0)=0 ch u'(1)=0
#Dvs Dirichlet vid vänster ändpunkt och Neumann vid höger
#q(x) är alltså=0 så att från 4.1 blir T=A
#Ändrar i funktionen från 4.1 så kan ta emot olika randvillkor

def FDMSturmLiouville(L, q, N=1000, BCleft=Dirichlet(0), BCright=Dirichlet(0)):
    dx, grid, A, BCcorr = FDMd2dx2(L, BCleft, BCright, N)
    Q = sparse.diags(q, dtype=None)
    T=A-Q
    return dx, grid, T


#Anropar funktionen med L=1, q(x)=0 och randvillkoren enl. uppgiften

def f43():
    L=1
    N=1000
    dx, grid, T = FDMSturmLiouville(L, np.zeros(N), N, Dirichlet(0), Neumann(0))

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

# u'' = λu
# u(x) = a*sin(λu) + b*cos(λu)
# u(0) = b*cos(0) = u'(1) = a*λ*cos(λ) = 0
# Trivial lösning a=b=0, annars λ = -k**2 där
# u(x) = b*cos(kx) där k = (2n - 1)*pi/2 för n = 1, 2, ...
# detta ger λ = -((2n-1)*pi)**2/4 för n = 1, 2, ...

#4.5 
def f45():
    err = []
    Ns = []
    for i in range(5):
        L=1
        N=500*2**i-1
        dx, grid, T = FDMSturmLiouville(L, np.zeros(N), N, Dirichlet(0), Neumann(0))
        #Beräkna egenvärden och egenvektorer
        E, V = spalg.eigs(T.tocsc(), k=3, sigma=0)
        #Sortera efter minsta absolutbelopp enl. uppgift
        ind = np.argsort(np.abs(E))
        E = E[ind]
        V = V[:, ind].real
        #Beräknar skillnaden mellan diskreta egenvärden och analytiska egenvärden
        err.append([np.abs(E[k] + ((2*(k+1)-1)*np.pi)**2/4) for k in range(3)])
        Ns.append(N)
        if N == 499:
            print("dx =", dx)
            for k in range(3):
                print(f"λ{k+1} = {E[k].real:.8f}")

    err = np.array(err)
    Ns = np.array(Ns)
    #Plottar lambda 1 err, lambda 2 err, samt lambda 3 err som funktion av N.
    plt.figure()
    plt.loglog(1/Ns, err[:, 0])
    plt.loglog(1/Ns, err[:, 1])
    plt.loglog(1/Ns, err[:, 2])
    plt.loglog(1/Ns, (1/Ns)**2)
    plt.xlabel("h size")
    plt.ylabel("error size")
    plt.legend(["∆λ1","∆λ2","∆λ3", "O(h**2)"])
    plt.show()
    
    # Plottar ut de tre första egenvektorerna (lägger till 0:or för egenvektorerna i början, samt 0:a i grid.)
    plt.figure()
    plt.plot(np.concatenate(([0], grid)), np.vstack((np.zeros((1, 3)), V)))
    plt.legend(["Mod 1", "Mod 2", "Mod 3"])
    plt.show()

def StatSchrödinger(V, N=1000):
    #antal egenvärden och egenvektorer som ska beräknas
    n=5
    L=1
    q = []
    #beräknar V(x) för varje del
    for i in range(N):
        q.append(V(L/N*(i+1)))
    np.array(q)
    dx, grid, T = FDMSturmLiouville(L, q, N)
    
    #beräknar egenvärden och egenvektorer
    lams, psis = spalg.eigs(T.tocsc(), k=n, sigma=0)
    
    #sortering av egenvärden/vektorer i storleksordning
    ind = np.argsort(np.abs(lams))
    lams = lams[ind].real
    #Tar absolutbeloppet av varje element för varje psi samt sorterar
    psis = np.real(psis[:, ind])
    #Kvaderar varje element för varje psi därefter normerar varje psi_sq för sig (kolonnvektorer)
    psis_sq = np.square(psis)     
    for i in range(n):
        psis_sq[:, i] /= np.sum(psis_sq[:, i])
    
    #lägger till 0:an på början
    grid = np.concatenate(([0], grid))
    #inför skalningsfaktorerna
    C=0.05
    D=1
    #inför Ek, grundenergin
    Ek = 1
    
    print(lams)
    
    legends = []
    for i in range(n):
        plt.plot(grid, np.concatenate(([0], C*psis[:, i])) + Ek*np.ones(N+1))
        plt.plot(grid, np.concatenate(([0], D*psis_sq[:, i])) + Ek*np.ones(N+1), '--')
        legends += [f"ψ_{i+1}", f"|ψ_{i+1}|^2"]
    plt.plot(grid, Ek*np.ones(N+1), 'k')
    plt.legend(legends, loc='upper right')
    plt.show()

#5.2
def f52():
    def V(x):
        return 0
    StatSchrödinger(V)

#5.3
def f53():
    def V(x):
        if (0.6 < x and x < 0.7) or (0.3 < x and x < 0.4):
            return 1000
        else:
            return 0
    StatSchrödinger(V)

f52()