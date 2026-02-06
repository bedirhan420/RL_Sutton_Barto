import numpy as np
import matplotlib.pyplot as plt
import os

class GridWorldDP:
    def __init__(self,size=4):
        self.size = size
        self.grid = np.zeros((size,size))
        
        # Ortam Kurulumu
        self.grid[1, 1] = 1 # Duvar
        self.grid[1, 3] = 2 # Tuzak (Kötü Son)
        self.grid[3, 3] = 3 # Hazine (İyi Son)
        
        self.gamma = 0.9
        self.noise = 0.2
    
    def get_transitions_probs(self, state, action):
        """
        Dynamic Programming model based dır
        "Ben buradayım, bunu yaparsam ne olur?" sorusunun matematiksel cevabı.
        (Model P(s' | s, a))
        Deterministik değil, olasılıklıdır.
        Bize şunu döndürür: [(Olasılık, Yeni_Durum, Ödül), ...]
        """
        row,col = state
        
        if self.grid[row,col] in [2,3]:
            return [(1.0, state, 0)]
        
        possible_actions = []
        if action == 0: possible_actions = [(0.8, 0), (0.1, 2), (0.1, 3)]
        elif action == 1: possible_actions = [(0.8, 1), (0.1, 2), (0.1, 3)]
        elif action == 2: possible_actions = [(0.8, 2), (0.1, 0), (0.1, 1)]
        elif action == 3: possible_actions = [(0.8, 3), (0.1, 0), (0.1, 1)]
        
        transitions = []
        
        for prob,act in possible_actions:
            d_row,d_col = 0,0
            if act==0: d_row = -1
            elif act==1: d_row = 1
            elif act==2: d_col = -1
            elif act==3: d_col = 1
            
            new_r , new_c = row + d_row,col + d_col
            
            new_r = max(0,min(new_r,self.size-1)) 
            new_c = max(0,min(new_c,self.size-1))             
            
            if self.grid[new_r, new_c] == 1:
                new_r, new_c = row, col
            
            #Ödül Kontrolü (R(s,a,s'))
            cell_type = self.grid[new_r, new_c]
            reward = -1 # Adım cezası
            if cell_type == 3: reward = 100 # Hazine
            elif cell_type == 2: reward = -100 # Tuzak
            
            next_state = (new_r,new_c)
            transitions.append((prob,next_state,reward))
        
        return transitions

def get_mse(V_c,V_t):
    return np.mean((V_c-V_t)**2)

def policy_iteration(env,theta=0.001,V_true=None):
    """
    Policy Iteration Algorithm (Sutton & Barto, Section 4.3)
    
    1. Initialization
       V(s) in R and pi(s) in A(s) arbitrarily for all s in S
    
    2. Policy Evaluation
       Loop:
         Delta <- 0
         For each s in S:
           v <- V(s)
           V(s) <- sum_{s',r} p(s',r|s,pi(s)) [r + gamma * V(s')]
           Delta <- max(Delta, |v - V(s)|)
       until Delta < theta (small positive number)
    
    3. Policy Improvement
       policy-stable <- true
       For each s in S:
         old-action <- pi(s)
         pi(s) <- argmax_a sum_{s',r} p(s',r|s,a) [r + gamma * V(s')]
         If old-action != pi(s), then policy-stable <- false
       If policy-stable:
         if V_true:
            return (V, policy, errors, snapshots)
         else:
            return (V, policy)
    """
    V = np.zeros((env.size,env.size))
    policy = np.random.randint(0,4,(env.size,env.size))
    errors = []
    snapshots = []
    i=0
    while True:
        if V_true is not None:
            errors.append(get_mse(V, V_true))
            if i in [1, 2, 3]: snapshots.append((np.copy(V), np.copy(policy)))
        # Policy Evaluaiton
        while True:
            delta = 0
            for r in range(env.size):
                for c in range(env.size):
                    state = (r,c)
                    if env.grid[r,c] in [1,2,3]: continue
                    v_old = V[r,c]
                    action = policy[r,c]
                    v_new = 0
                    transitions = env.get_transitions_probs(state,action)
                    for prob,next_state,reward in transitions:
                        nr,nc = next_state
                        v_new += prob*(reward + env.gamma*V[nr,nc])
                    delta += max(delta,abs(v_old-v_new))
                    V[r,c] = v_new
            if delta < theta:
                break
        
        # Policy Improvement
        policy_stable = True
        for r in range(env.size):
            for c in range(env.size):
                state = (r,c)
                if env.grid[r,c] in [1, 2, 3]: continue
                old_action = policy[r,c]
                
                action_values = []
                for action in range(4):
                    val = 0
                    transitions = env.get_transitions_probs(state,action)
                    for prob,next_state,reward in transitions:
                        nr,nc = next_state
                        val += prob*(reward + env.gamma*V[nr,nc])
                    action_values.append(val)
                best_action = np.argmax(action_values)
                policy[r,c] = best_action
                
                if old_action != best_action:
                    policy_stable = False
        
        i+=1
        print(f"PI Turu: {i}")
        
        if policy_stable:
            if V_true is not None: errors.append(get_mse(V, V_true)) 
            break
    
    if V_true is not None:
        return V, policy, errors, snapshots
    return V, policy

def value_iteration(env,theta=0.001,V_true=None):
    """
    Value Iteration Algorithm (Sutton & Barto, Section 4.5)
    
    Initialize array V arbitrarily (e.g., V(s) = 0 for all s in S+)
    Repeat
        Delta <- 0
        For each s in S:
            v <- V(s)
            V(s) <- max_a sum_{s',r} p(s',r|s,a) [r + gamma * V(s')]
            Delta <- max(Delta, |v - V(s)|)
    until Delta < theta
    if V_true:
        return (V, policy, errors, snapshots)
    else:
        return (V, policy)
    """
    
    # Tüm karelerin değerini 0la başlat
    V = np.zeros((env.size,env.size))
    policy = np.zeros((env.size,env.size),dtype=int)
    
    errors = []
    snapshots = []
    
    i = 0
    while True:
        if V_true is not None:
            errors.append(get_mse(V, V_true))
            if i in [1, 3, 10]: snapshots.append((np.copy(V), np.copy(policy)))
            
        delta = 0
        for r in range(env.size):
            for c in range(env.size):
                state = (r,c)
                
                # Duvar veya Bitiş ise atla
                if env.grid[r, c] == 1 or env.grid[r, c] in [2, 3]:
                    continue
                
                # Bellman Optimal Denklemi
                # Her yönü dene, en yüksek puanı vereni bul
                action_values = []
                for action in range(4):
                    v_action = 0
                    transitions = env.get_transitions_probs(state,action)
                    for prob,next_state,reward in transitions:
                        nr,nc = next_state
                        # Formül: Olasılık * (Ödül + Gamma * Gelecek_Değer)
                        v_action += prob * (reward + env.gamma*V[nr,nc])
                    action_values.append(v_action)
                # En iyiyi seç   
                best_value = max(action_values)
                delta = max(delta,abs(best_value - V[r,c]))
                V[r,c] = best_value
                # Politkayı güncelle
                policy[r, c] = np.argmax(action_values)  
                
        i += 1
        if delta < theta:
            print(f"VI Yakınsadı! Toplam {i} tur.")
            break
    
    if V_true is not None:
        return V, policy, errors, snapshots
    return V, policy

def draw_annotations(ax, env, V, policy, font_size=10):
    """
    Bu fonksiyon hem ana grafik hem de evrim grafikleri için
    karelerin üzerine yazı ve okları yazar.
    """
    arrows = {0: '↑', 1: '↓', 2: '←', 3: '→'}
    
    for r in range(env.size):
        for c in range(env.size):
            # 1. DUVAR
            if env.grid[r, c] == 1:
                ax.text(c, r, "DUVAR", ha='center', va='center', 
                        fontweight='bold', color='white',  
                        bbox=dict(facecolor='black', alpha=0.8), fontsize=font_size)
                continue
            
            # 2. TUZAK
            if env.grid[r, c] == 2:
                ax.text(c, r, "TUZAK\n-100", ha='center', va='center', 
                        fontweight='bold', color='white', fontsize=font_size)
                continue
            
            # 3. HAZİNE
            if env.grid[r, c] == 3:
                ax.text(c, r, "HAZİNE\n+100", ha='center', va='center', 
                        fontweight='bold', color='white', fontsize=font_size)
                continue
            
            # 4. NORMAL KARELER (Değer + Ok)
            text_color = 'black'
            val = V[r, c]
            direction = arrows[policy[r, c]]
            
            display_text = f"{val:.1f}\n{direction}"
            ax.text(c, r, display_text, ha='center', va='center', 
                    color=text_color, fontsize=font_size, fontweight='bold')

def compare_algorithms(env):
    print("\n--- KARŞILAŞTIRMA BAŞLIYOR ---")
    V_true, _ = value_iteration(env, theta=1e-10)
    
    print("Value Iteration Çalışıyor...")
    _, _, vi_errors, vi_snaps = value_iteration(env, V_true=V_true)
    
    print("Policy Iteration Çalışıyor...")
    _, _, pi_errors, pi_snaps = policy_iteration(env, V_true=V_true)
    
    # 1. Hata Grafiği
    plt.figure(figsize=(10, 4))
    plt.plot(vi_errors, label='Value Iteration')
    plt.plot(pi_errors, label='Policy Iteration', marker='o')
    plt.yscale('log'); plt.title('Yakınsama Hızı'); plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig("3_DP/karsilastirma.png"); plt.close()
    
    # 2. Evrim Grafiği (ARTI OKLAR VE DEĞERLERLE)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # VI Satırı
    for i, ax in enumerate(axes[0]):
        if i < len(vi_snaps):
            v_snap, p_snap = vi_snaps[i]
            im = ax.imshow(np.ma.masked_where(env.grid==1, v_snap), cmap='RdYlGn')
            draw_annotations(ax, env, v_snap, p_snap, font_size=8) # Küçük font
            ax.set_title(f"VI - Adım {[1,3,10][i]}")
        ax.axis('off')
        
    # PI Satırı
    for i, ax in enumerate(axes[1]):
        if i < len(pi_snaps):
            v_snap, p_snap = pi_snaps[i]
            im = ax.imshow(np.ma.masked_where(env.grid==1, v_snap), cmap='RdYlGn')
            draw_annotations(ax, env, v_snap, p_snap, font_size=8) # Küçük font
            ax.set_title(f"PI - Adım {i+1}")
        ax.axis('off')
        
    plt.suptitle("Algoritmaların Evrimi (Değerler ve Stratejiler)")
    plt.tight_layout()
    plt.savefig("3_DP/evrim.png"); plt.show()
    print("Grafikler kaydedildi.")

def visualize_and_save(env, V, policy, filename, title):
    fig, ax = plt.subplots(figsize=(6, 6))
    masked_V = np.ma.masked_where(env.grid == 1, V)
    im = ax.imshow(masked_V, cmap='RdYlGn', origin='upper')
    
    # Yardımcı fonksiyonu kullanarak çiz
    draw_annotations(ax, env, V, policy, font_size=12)
    
    ax.set_xticks([]); ax.set_yticks([])
    plt.title(title, fontsize=14)
    plt.colorbar(im, label='Değer (V)')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    
if __name__ == "__main__":
    env = GridWorldDP(size=4)
    
    V_pi , pi_pi = policy_iteration(env)
    visualize_and_save(env,V_pi,pi_pi,"3_DP/pi_sonuc.png", "Policy Iteration Sonuç")
    
    V_vi , pi_vi = value_iteration(env)
    visualize_and_save(env,V_vi,pi_vi,"3_DP/vi_sonuc.png", "Value Iteration Sonuç")
    
    compare_algorithms(env)