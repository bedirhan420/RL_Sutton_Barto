import numpy as np
import matplotlib.pyplot as plt
import os

class GridWorld:
    def __init__(self, size=4):
        self.size = size
        self.grid = np.zeros((size, size))
        self.grid[1, 1] = 1 # Duvar
        self.grid[1, 3] = 2 # Tuzak
        self.grid[3, 3] = 3 # Hazine
        self.start_pos = (0, 0)
        self.agent_pos = self.start_pos
        self.noise = 0.2 # Kaygan zemin
        
    def reset(self):
        self.agent_pos = self.start_pos
        return self.agent_pos
    
    def step(self, action):
        """
        Model yok! Olasılıklar burada gizli.
        Ajan sadece sonucu görür.
        """
        row, col = self.agent_pos
        
        # Stokastik Hareket (Noise)
        if np.random.rand() < self.noise:
            actual_action = np.random.randint(0, 4)
        else:
            actual_action = action
            
        d_row, d_col = 0, 0
        if actual_action == 0: d_row = -1
        elif actual_action == 1: d_row = 1
        elif actual_action == 2: d_col = -1
        elif actual_action == 3: d_col = 1
        
        new_r = max(0, min(row + d_row, self.size - 1))
        new_c = max(0, min(col + d_col, self.size - 1))
        
        if self.grid[new_r, new_c] == 1: # Duvar
            new_r, new_c = row, col
            
        self.agent_pos = (new_r, new_c)
        cell_type = self.grid[new_r, new_c]
        
        reward = -1 # Adım cezası 
        done = False
        if cell_type == 3: reward = 100; done = True
        elif cell_type == 2: reward = -100; done = True
            
        return (new_r, new_c), reward, done

def get_mse(Q_current, V_true):
    # Q tablosundan V tablosunu çıkar (V(s) = max_a Q(s,a))
    V_current = np.max(Q_current, axis=2)
    return np.mean((V_current - V_true)**2)

def draw_annotations(ax, env, Q, font_size=8):
    V = np.max(Q, axis=2)
    policy = np.argmax(Q, axis=2)
    arrows = {0: '↑', 1: '↓', 2: '←', 3: '→'}
    
    for r in range(env.size):
        for c in range(env.size):
            if env.grid[r, c] == 1:
                ax.text(c, r, "DUVAR", ha='center', va='center', color='white', bbox=dict(facecolor='black'))
                continue
            if env.grid[r, c] == 2:
                ax.text(c, r, "TUZAK", ha='center', va='center', color='white', fontweight='bold')
                continue
            if env.grid[r, c] == 3:
                ax.text(c, r, "HAZİNE", ha='center', va='center', color='white', fontweight='bold')
                continue
            
            # Değer ve Ok
            val = V[r, c]
            # Eğer o kare hiç ziyaret edilmediyse (0.0) ok çizme
            if val == 0 and np.all(Q[r,c] == 0):
                txt = "0.0"
            else:
                txt = f"{val:.1f}\n{arrows[policy[r, c]]}"
            
            ax.text(c, r, txt, ha='center', va='center', color='black', fontsize=font_size, fontweight='bold')
            
def on_policy_mc(env,episodes,gamma=0.9,epsilon=0.1,V_true=None):
    """
    On-policy First-visit MC Control (Sutton & Barto, Section 5.6)
    Initialize:
        Q(s,a) arbitrarily
        Returns(s,a) -> empty list
        pi <- epsilon-greedy(Q)
        
    Repeat for each episode:
        Generate an episode using pi
        G <- 0
        Loop for each step t = T-1 down to 0:
            G <- gamma * G + R_{t+1}
            Unless (St, At) appears in S0,A0...St-1,At-1:
                Append G to Returns(St, At)
                Q(St, At) <- average(Returns(St, At))
    """
    # Q tablosu
    Q = np.zeros((env.size,env.size,4))
    # Ortalama
    N = np.zeros((env.size,env.size,4))
    
    errors = []
    snapshots = []
    
    for e in range(episodes):
        # Episode oluşturma (Behavior Policy , epsion greedy)
        episode = []
        state = env.reset()
        done = False
        while not done:
            if np.random.rand() < epsilon:
                action = np.random.randint(4)
            else:
                action = np.argmax(Q[state[0],state[1]])
            
            next_state , reward, done = env.step(action)
            episode.append((state,action,reward))
            state = next_state
        # Geriye doğru öğrenme
        G= 0 
        visited_sa = set()
        for i in reversed(range(len(episode))):
            s,a,r = episode[i]
            G = r + gamma*G
            # ilk ziyaret
            if (s,a) not in visited_sa:
                visited_sa.add((s,a))
                N[s][a] += 1
                # Arttırımlı Ortalama 
                # Q_new <- Q_old + (1/N)*(G-Q_old)
                Q[s][a] += (1 / N[s][a])*(G - Q[s][a])
                
        if V_true is not None:
            errors.append(get_mse(Q,V_true))
            if e in [10,100,episodes-1]:
                snapshots.append(np.copy(Q))
    
    return Q,errors,snapshots

def off_policy_mc(env, episodes, gamma=0.9, epsilon=0.3, V_true=None):
    """
    Off-policy MC Control (Sutton & Barto, Section 5.10)
    
    Initialize:
        Q(s,a) arbitrarily
        C(s,a) <- 0 (Cumulative weights)
        pi <- greedy(Q) (Target Policy)
        
    Repeat for each episode:
        b <- epsilon-soft policy (Behavior Policy)
        Generate episode using b: S0, A0, ...
        G <- 0
        W <- 1
        Loop for t = T-1 down to 0:
            G <- gamma * G + R_{t+1}
            C(St, At) <- C(St, At) + W
            Q(St, At) <- Q(St, At) + (W / C(St, At)) * (G - Q(St, At))
            pi(St) <- argmax_a Q(St, a)
            If At != pi(St) then Exit Loop (Probability 0)
            W <- W * (1 / b(At|St))
    """
    # Q tablosu
    Q = np.zeros((env.size, env.size, 4))
    # Kümülatif Ağırlıklar
    C = np.zeros((env.size, env.size, 4))
    
    errors = []
    snapshots = []
    
    for e in range(episodes):
        # episode oluşturma (Behavior Policy 'b' ile)
        # pff policyde Behavior daha çok keşfetmeli (Yüksek epsilon)
        episode = []
        state = env.reset()
        done = False
        
        while not done:
            # Behavior policy b : epsilon-greedy
            if np.random.rand()<epsilon:
                action = np.random.randint(4)
                prob_b = epsilon/4 + (1-epsilon) if np.argmax(Q[state]) == action else epsilon/4
            else:
                # greedy with respect to Q
                action = np.argmax(Q[state[0],state[1]])
            
            next_state, reward, done = env.step(action)
            episode.append((state,action,reward))
            state = next_state
            if len(episode) > 500:break
        # Update (target policy pi)
        G = 0
        W = 1
        
        for i in reversed(range(len(episode))):
            s, a, r = episode[i]
            G = r + gamma*G
            
            C[s][a] += W
            Q[s][a] += (W/C[s][a]) * (G - Q[s][a])
            
            # target policy , greedy
            best_action = np.argmax(Q[s[0],s[1]])
            
            if a!=best_action: break # b != pi , zinciri kır
            
            # önem örneklem ağırlığı güncellemesi
            # W <- W * (pi(a|s) / b(a|s))
            # pi(a|s) = 1 , deterministic
            # b(a|s) = Epsilon-greedy olasılığı , stochastic
            prob_b = epsilon / 4
            if a == best_action:
                prob_b += (1.0-epsilon)
            
            W = W * (1.0/prob_b)
            
        if V_true is not None:
            errors.append(get_mse(Q,V_true))
            if e in [10,100,episodes-1]:
                snapshots.append(np.copy(Q))
    
    return Q, errors, snapshots

def value_iteration_for_ref(env, gamma=0.9, theta=1e-5):
    """
    Monte Carlo ortamının (Model-Free) kurallarını 
    matematiksel olarak simüle edip Gerçek V* değerini bulur.
    """
    V = np.zeros((env.size, env.size))
    
    # Ortamın fizik kuralları (GridWorld sınıfındaki step fonksiyonunun aynısı)
    # Noise = 0.2
    # %80 ihtimalle istenen hareket
    # %20 ihtimalle rastgele hareket (Bu rastgeleliğin içinde %25 yine istenen hareket var)
    # Toplam İstenen Hareket Olasılığı: 0.8 + (0.2 * 0.25) = 0.85
    # Diğer 3 Yön Olasılığı: (0.2 * 0.25) = 0.05
    
    prob_target = 0.85
    prob_noise = 0.05
    
    print("Referans V* hesaplanıyor (DP - Value Iteration)...")
    
    while True:
        delta = 0
        for r in range(env.size):
            for c in range(env.size):
                # Terminal durumlar veya Duvar
                if env.grid[r, c] in [2, 3]: 
                    continue
                if env.grid[r, c] == 1:
                    continue
                
                # Bellman Optimality Equation
                action_values = []
                for action in range(4): # Ajanın seçtiği hareket
                    v_action = 0
                    
                    # Gerçekleşebilecek 4 ihtimali topla
                    for actual_action in range(4):
                        # Olasılık belirle
                        prob = prob_target if actual_action == action else prob_noise
                        
                        # Hareket fiziği
                        d_r, d_c = 0, 0
                        if actual_action == 0: d_r = -1
                        elif actual_action == 1: d_r = 1
                        elif actual_action == 2: d_c = -1
                        elif actual_action == 3: d_c = 1
                        
                        nr = max(0, min(r + d_r, env.size - 1))
                        nc = max(0, min(c + d_c, env.size - 1))
                        
                        # Duvar kontrolü
                        if env.grid[nr, nc] == 1:
                            nr, nc = r, c
                            
                        # Ödül kontrolü
                        reward = -1
                        if env.grid[nr, nc] == 3: reward = 100
                        elif env.grid[nr, nc] == 2: reward = -100
                        
                        # Beklenen değer
                        # Eğer terminale girdiyse V[nr,nc] 0 kabul edilir (veya hedef ödülü alınır biter)
                        # Basitlik için terminal durumu 0 döner varsayıyoruz (GridWorld yapısı gereği)
                        v_next = 0 if env.grid[nr, nc] in [2, 3] else V[nr, nc]
                        
                        v_action += prob * (reward + gamma * v_next)
                    
                    action_values.append(v_action)
                
                best_val = max(action_values)
                delta = max(delta, abs(best_val - V[r, c]))
                V[r, c] = best_val
                
        if delta < theta:
            break
            
    return V

if __name__ == "__main__":
    env = GridWorld(size=4)
    
    # 1. Referans (Ground Truth) Hesabı
    V_true = value_iteration_for_ref(env)
    
    episodes = 5000
    
    # 2. On-Policy MC
    print(f"\n--- On-Policy MC Çalışıyor ({episodes} ep) ---")
    Q_on, err_on, snaps_on = on_policy_mc(env, episodes, epsilon=0.1, V_true=V_true)
    
    # 3. Off-Policy MC
    print(f"\n--- Off-Policy MC Çalışıyor ({episodes} ep) ---")
    Q_off, err_off, snaps_off = off_policy_mc(env, episodes, epsilon=0.3, V_true=V_true)
    
    # --- GRAFİK 1: HATA KARŞILAŞTIRMA ---
    plt.figure(figsize=(10, 5))
    plt.plot(err_on, label='On-Policy (First Visit)', alpha=0.8, linewidth=2)
    plt.plot(err_off, label='Off-Policy (Importance Sampling)', alpha=0.6, linewidth=1.5)
    plt.yscale('log')
    plt.title('On-Policy vs Off-Policy Yakınsama (MSE)')
    plt.xlabel('Episode')
    plt.ylabel('Hata (Log Scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("4_MC/mc_karsilastirma.png")
    print("Karşılaştırma grafiği kaydedildi: mc_karsilastirma.png")
    
    # --- GRAFİK 2: EVRİM ---
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    # Snapshot alınan episode anları (kod içinde [10, 100, son] olarak ayarlı)
    titles = ["Başlangıç (Ep 10)", "Orta (Ep 100)", f"Son (Ep {episodes})"]
    
    # On-Policy Satırı
    for i, ax in enumerate(axes[0]):
        if i < len(snaps_on):
            im = ax.imshow(np.max(snaps_on[i], axis=2), cmap='RdYlGn')
            draw_annotations(ax, env, snaps_on[i])
            ax.set_title(f"On-Policy: {titles[i]}")
        ax.axis('off')
        
    # Off-Policy Satırı
    for i, ax in enumerate(axes[1]):
        if i < len(snaps_off):
            im = ax.imshow(np.max(snaps_off[i], axis=2), cmap='RdYlGn')
            draw_annotations(ax, env, snaps_off[i])
            ax.set_title(f"Off-Policy: {titles[i]}")
        ax.axis('off')

    plt.suptitle("Monte Carlo Yöntemlerinin Evrimi")
    plt.tight_layout()
    plt.savefig("4_MC/mc_evrim.png")
    print("Evrim grafiği kaydedildi: mc_evrim.png")
    plt.show()
            
            
            