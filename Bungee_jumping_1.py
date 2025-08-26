import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# KONSTANTE
g=9.81          # gravitacijska akceleracija
cd=0.5          # koeficijent otpora zraka za kuglu
rhoz=1.225      # gustoča zraka
A=0.0004718     # tlocrtna površina kugle
mi=0.004        # linijska gustoča uža
mc=0.0196       # masa kugle
L=0.6           # duljina užeta
k=13.114        # koeficijent elastičnosti užeta

# DIFERENCIJALNE JEDNADŽBE
def pad_s_uzetom(t, x, v): # diferencijalna jednadžba za pad s užetom s uključenim otporom zraka
    dx_dt=v
    dv_dt=-g-((2*v**2)/(2*mc+mi*(L+x)))*(np.sign(v)*cd*rhoz*A+mi)
    return [dx_dt,dv_dt]

def elasticna(t, x, v): # diferencijalna jednadžba za pad pod utjecajm elastične sile užeta s uključenim otporom zraka
    dx_dt=v
    dv_dt=-g+(k/mc)*(-x-L)-np.sign(v)*(v**2)*(cd*rhoz*A)/(2*mc)
    return [dx_dt,dv_dt]

# RUNGE-KUTTA 4
# Funkcija prima dvije diferencijalne jednadžbe, početni položaj i brzinu gibanja, početno i krajnje vrijeme simulacije i N kao brij iteracija
def RK4_sustav_Bungee(f1,f2,x_0,v_0,t1,t2,N):
    dt=(t2-t1)/N        # dt se računa tako što vremenski interval simulacije pomnožimo s željenim brojem iteracija
    lista_t=[t1]
    lista_x=[x_0]
    lista_v=[v_0]
    lista_a=[f1(t1,x_0,v_0)[1]]     # Liste popunjavamo zadanim početnim vrijednostima
    while lista_t[-1]<t2:
        t=lista_t[-1]
        # Provjeravamo koji uvjet položaj kuglice zadovoljava i odlučujemo koju diferencijalnu koristiti za dati trenutak
        if (-lista_x[-1])<L:                                # Ako kuglica još nije pala za duljinu užeta koristimo f1
            k1_x=dt*f1(t,lista_x[-1],lista_v[-1])[0]        # Numeričko rješavanje izabrane diferencijalne metodom RK4
            k1_v=dt*f1(t,lista_x[-1],lista_v[-1])[1]
            k2_x=dt*f1(t+0.5*dt,lista_x[-1]+0.5*k1_x,lista_v[-1]+0.5*k1_v)[0]
            k2_v=dt*f1(t+0.5*dt,lista_x[-1]+0.5*k1_x,lista_v[-1]+0.5*k1_v)[1]
            k3_x=dt*f1(t+0.5*dt,lista_x[-1]+0.5*k2_x,lista_v[-1]+0.5*k2_v)[0]
            k3_v=dt*f1(t+0.5*dt,lista_x[-1]+0.5*k2_x,lista_v[-1]+0.5*k2_v)[1]
            k4_x=dt*f1(t+dt,lista_x[-1]+k3_x,lista_v[-1]+k3_v)[0]
            k4_v=dt*f1(t+dt,lista_x[-1]+k3_x,lista_v[-1]+k3_v)[1]
            x2=lista_x[-1]+(k1_x+2*k2_x+2*k3_x+k4_x)/6
            v2=lista_v[-1]+(k1_v+2*k2_v+2*k3_v+k4_v)/6
            a2=f1(t,x2,v2)[1]                               # Nova vrijednosti položaja brzine iakceleracije za kuglice
        if (-lista_x[-1])>=L:       # Ako je uže rastegnuto više od svoje početne vrijednosti koristimo f2
            k1_x=dt*f2(t,lista_x[-1],lista_v[-1])[0]
            k1_v=dt*f2(t,lista_x[-1],lista_v[-1])[1]
            k2_x=dt*f2(t+0.5*dt,lista_x[-1]+0.5*k1_x,lista_v[-1]+0.5*k1_v)[0]
            k2_v=dt*f2(t+0.5*dt,lista_x[-1]+0.5*k1_x,lista_v[-1]+0.5*k1_v)[1]
            k3_x=dt*f2(t+0.5*dt,lista_x[-1]+0.5*k2_x,lista_v[-1]+0.5*k2_v)[0]
            k3_v=dt*f2(t+0.5*dt,lista_x[-1]+0.5*k2_x,lista_v[-1]+0.5*k2_v)[1]
            k4_x=dt*f2(t+dt,lista_x[-1]+k3_x,lista_v[-1]+k3_v)[0]
            k4_v=dt*f2(t+dt,lista_x[-1]+k3_x,lista_v[-1]+k3_v)[1]
            x2=lista_x[-1]+(k1_x+2*k2_x+2*k3_x+k4_x)/6
            v2=lista_v[-1]+(k1_v+2*k2_v+2*k3_v+k4_v)/6
            a2=f2(t,x2,v2)[1]
        t=t+dt                  # Nakon završene iteracije rješavanja dif. jednadžbe povečavamo vrijednost vremena za dt
        lista_t.append(t)       
        lista_x.append(x2)
        lista_v.append(v2)
        lista_a.append(a2)      # U liste pohranjujemo nove vrijednosti položaja, brzine i akceleracije
    return [lista_t,lista_x,lista_v,lista_a]        # Nakon izvršenih svih iteracije funkcija vraća popunjene liste vremena, položaja brzine i akceleracije

# POZIV FUNKCIJE RK4
t,x,v,a=RK4_sustav_Bungee(pad_s_uzetom,elasticna,-1e-2,0,0,4,50000)

# ČITANJE EKSPERIMENTALNIH PODATAKA IZ EXCELA
file_path = "rezultati mjerenja završni.xlsx"
sheet_name = "t0"
decimale = 3        # broj decimala na koje zaokružujemo eksperimentalne podatke
df = pd.read_excel(file_path, sheet_name=sheet_name)
df.columns = ['t', 'y', 'v']
df = df.iloc[1:]
t2 = [round(float(x), decimale) for x in df['t']]
y2 = [round(float(x), decimale) for x in df['y']]
v2 = [round(float(x), decimale) for x in df['v']]  # Liste eksperimentalnih podataka izvučene iz excela

# CRTANJE GRAFOVA
plt.plot(t, x, label="teorija",color="blue")        # Crtanje x-t grafa
plt.plot(t2,y2, label="eksperiment",color="red")
plt.title("x-t graf kuglice")
plt.ylabel("x(t) [m]")
plt.xlabel("t [s]")
plt.grid()
plt.legend(loc="upper right")
plt.savefig("V1_x-t_Bungee.png")
plt.close()

plt.plot(t, v, label="teorija",color="blue")        # Crtanje v-t grafa
plt.plot(t2,v2, label="eksperiment",color="red")
plt.title("$v_x$-t graf kuglice")
plt.ylabel("$v_x$(t) [m/s]")
plt.xlabel("t [s]")
plt.grid()
plt.legend()
plt.savefig("V1_v_t_Bungee.png")
plt.close()

plt.plot(t, a, color="blue")                        # Crtanje a.t grafa
plt.title("$a_x$-t graf kuglice")
plt.ylabel("$a_x$(t) [m/s^2]")
plt.xlabel("t [s]")
plt.grid()
plt.savefig("V1_a_t_Bungee.png")
plt.close()