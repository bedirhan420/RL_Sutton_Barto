import numpy as np
import matplotlib.pyplot as plt

class GridWorld:
    def __init__(self, size=4):
        self.size = size
        self.grid = np.zeros((size, size))
        self.grid[1, 1] = 1 # Duvar
        self.grid[1, 3] = 2 # Tuzak (-100)
        self.grid[3, 3] = 3 # Hazine (+100)
        self.start_pos = (0, 0)
        self.agent_pos = self.start_pos
        self.noise = 0.1 # Kaygan zemin ihtimali
        
    def reset(self):
        self.agent_pos = self.start_pos
        return self.agent_pos

    def step(self, action):
        # 0:Yukarı, 1:Aşağı, 2:Sol, 3:Sağ
        row, col = self.agent_pos
        
        # Noise (Stochasticity)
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
        
        reward = -1 # Adım maliyeti
        done = False
        if cell_type == 3: reward = 100; done = True
        elif cell_type == 2: reward = -100; done = True
            
        return (new_r, new_c), reward, done

def draw_annotations(ax, env, Q, font_size=8):
    """Q tablosuna göre Okları ve Değerleri çizer."""
    V = np.max(Q, axis=2)
    policy = np.argmax(Q, axis=2)
    arrows = {0: '↑', 1: '↓', 2: '←', 3: '→'}
    
    for r in range(env.size):
        for c in range(env.size):
            # Özel Kareler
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
            if val == 0 and np.all(Q[r,c] == 0):
                txt = "0.0"
            else:
                txt = f"{val:.1f}\n{arrows[policy[r, c]]}"
            
            # Yazı rengi (koyu arka plan için beyaz, açık için siyah)
            ax.text(c, r, txt, ha='center', va='center', color='black', fontsize=font_size, fontweight='bold')

def get_mse(Q, V_true):
    V_pred = np.max(Q, axis=2)
    return np.mean((V_pred - V_true)**2)

def get_greedy_action(Q,state):
    # Eşitlik durumunda rastgele seçimi engelle
    q_vals = Q[state[0],state[1]]
    max_val = np.max(q_vals)
    ties = np.where(q_vals == max_val)[0]
    return np.random.choice(ties)

def get_behavior_probs(Q,state,epsilon):
    # epsilon greedy olasılık dağılımı
    probs = np.ones(4)*(epsilon/4)
    best_a = get_greedy_action(Q,state)
    probs[best_a] += (1.0 - epsilon)
    return probs

def n_step_sarsa(env, n=3, episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1, V_true=None):
    """
    n-step Sarsa (On-Policy) (Sutton & Barto 2nd Ed. - Sec 7.2):
    -------------------------------------------------
    Initialize Q(s, a) arbitrarily
    Repeat (for each episode):
        Initialize S_0 != terminal
        Select A_0 using policy (epsilon-greedy)
        T <- infinity
        For t = 0, 1, 2, ...:
            If t < T:
                Take action A_t, observe R_{t+1}, S_{t+1}
                If S_{t+1} is terminal:
                    T <- t + 1
                Else:
                    Select A_{t+1} using policy (epsilon-greedy)
            
            tau <- t - n + 1 (Time step whose estimate is being updated)
            If tau >= 0:
                G <- sum_{i=tau+1}^{min(tau+n, T)} gamma^{i-tau-1} * R_i
                If tau + n < T:
                    G <- G + gamma^n * Q(S_{tau+n}, A_{tau+n})
                Q(S_tau, A_tau) <- Q(S_tau, A_tau) + alpha * [G - Q(S_tau, A_tau)]
            Until tau = T - 1
    """
    
    Q = np.zeros((env.size,env.size,4))
    errors = []
    snapshots = []
    
    for e in range(episodes):
        states = [env.reset()]
        actions = []
        rewards = [0] 
        # a
        probs = get_behavior_probs(Q,states[0],epsilon)
        actions.append(np.random.choice(4,p=probs))
        
        T = float('inf')
        t=0
        
        while True:
            if t<T:
                next_state,reward,done = env.step(actions[t])
                states.append(next_state)
                rewards.append(reward)
                
                if done:
                    T = t +1
                else:
                    # a'
                    next_probs= get_behavior_probs(Q,next_state,epsilon)
                    next_action = np.random.choice(4,p=next_probs)
                    actions.append(next_action)
            tau = t - n + 1
            if tau >= 0:
                G = 0
                upper_limit = int(min(tau + n, T))
                for i in range(tau+1,upper_limit+1):
                    G += (gamma**(i-tau-1))*rewards[i]
                
                if tau+n < T:
                    # bootstrap
                    s_tn, a_tn,= states[tau+n],actions[tau+n]
                    G += (gamma**n)*Q[s_tn[0],s_tn[1],a_tn]
                
                # güncelleme
                s_tau, a_tau,= states[tau],actions[tau]
                Q[s_tau[0],s_tau[1],a_tau] += alpha*(G - Q[s_tau[0],s_tau[1],a_tau])
            
            if tau == T -1:
                break
            t += 1
        
        if V_true is not None: 
            errors.append(get_mse(Q,V_true))
            if e in [10, 50, episodes-1]:
                snapshots.append(np.copy(Q))
        
    return Q,errors,snapshots

def n_step_off_policy(env, n=3, episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1, V_true=None):
    """
    n-step Off-policy via Importance Sampling (Sutton & Barto 2nd Ed. - Sec 7.3):
    -------------------------------------------------
    Input: Behavior policy b (epsilon-greedy), Target policy pi (Greedy)
    Repeat (for each episode):
        Generate an episode using b: S0, A0, R1, ..., ST
        For t = 0, 1, ..., T-1:
            tau <- t - n + 1
            If tau >= 0:
                rho <- prod_{i=tau+1}^{min(tau+n, T-1)} (pi(A_i|S_i) / b(A_i|S_i))
                G <- sum_{i=tau+1}^{min(tau+n, T)} gamma^{i-tau-1} * R_i
                If tau + n < T:
                    G <- G + gamma^n * Q(S_{tau+n}, A_{tau+n})
                Q(S_tau, A_tau) <- Q(S_tau, A_tau) + alpha * rho * [G - Q(S_tau, A_tau)]
    """    
    
    Q = np.zeros((env.size,env.size,4))
    errors = []
    snapshots = []
    
    for e in range(episodes):
            episode_traj =[]
            state = env.reset()
            done = False
            
            while not done:
                b_probs = get_behavior_probs(Q,state,epsilon)
                action = np.random.choice(4,p=b_probs)
                next_state, reward, done = env.step(action)
                episode_traj.append((state,action,reward,b_probs[action]))
                state = next_state 
            
            T = len(episode_traj)
            
            for t in range(T):
                tau = t-n+1
                # örneklem önceliklendirmesi oranı rho
                if tau>=0:
                    rho = 1.0
                    limit_idx = min(tau + n, T)
                    for k in range(tau + 1, limit_idx):
                        s_k,a_k,_,b_prob = episode_traj[k]
                        best_a = get_greedy_action(Q,s_k)
                        pi_prob = 1.0 if a_k ==best_a else 0
                        rho *= (pi_prob/b_prob)
                        if rho==0:break # greedy değilse zinciri kır
                    
                    G=0
                    for i in range(tau+1,min(tau+n,T)+1):
                        r_i = episode_traj[i-1][2]
                        G += (gamma**(i-tau-1))*r_i
                        
                    if tau + n<T:
                        s_tn,a_tn,_,_ = episode_traj[tau+n]
                        G += (gamma**n)*Q[s_tn[0],s_tn[1],a_tn] 
                    
                    s_tau,a_tau,_,_ = episode_traj[tau]
                    Q[s_tau[0],s_tau[1],a_tau] += alpha*rho*(G-Q[s_tau[0],s_tau[1],a_tau])
            
            if V_true is not None: 
                errors.append(get_mse(Q,V_true))
                if e in [10, 50, episodes-1]:
                    snapshots.append(np.copy(Q))
        
    return Q,errors,snapshots

def n_step_q_sigma(env, n=3, episodes=500, alpha=0.1, gamma=0.9, epsilon=0.1, sigma=0.5, V_true=None):
    """
    n-step Q(sigma) (Unifying Algorithm) (Sutton & Barto 2nd Ed. - Sec 7.6):
    -------------------------------------------------
    Bu algoritma Sarsa (Sample) ve TreeBackup (Expectation) arasında interpolasyon yapar.
    sigma = 1 -> Sarsa
    sigma = 0 -> Tree Backup
    sigma = 0.5 -> Hibrit
    
    Loop for each step:
        ... (Adım at, S, A, R sakla) ...
        tau <- t - n + 1
        If tau >= 0:
            G <- 0
            If t + n < T:
                G <- Q(S_{t+n}, A_{t+n})
            For k = min(t+1, T) down to tau + 1:
                If k == T:
                    G <- R_T
                Else:
                    V_bar <- sum_a pi(a|S_k) * Q(S_k, a)
                    full_sample <- sigma * rho_k + (1 - sigma) * pi(A_k|S_k)/b(A_k|S_k) # Basitleştirilmiş
                    # Formülün orijinali daha karmaşıktır, burada ana fikir:
                    # G <- R_k + gamma * (sigma * G + (1-sigma) * V_bar)
                    # (Not: Importance sampling kısmı Off-policy için eklenir, 
                    # burada basitlik için On-policy sigma karışımı uyguluyoruz).
                    
                    term1 = sigma * G  (Sampling'den gelen)
                    term2 = (1 - sigma) * V_bar (Expectation'dan gelen)
                    G <- R_k + gamma * (term1 + term2)
            
            Q(S_tau, A_tau) += alpha * (G - Q(S_tau, A_tau))
    """
    
    Q = np.zeros((env.size,env.size,4))
    errors = []
    snapshots= []
    
    for e in range(episodes):
        states = [env.reset()]
        actions = []
        rewards = [0]
        # a0
        probs = get_behavior_probs(Q,states[0],epsilon)
        actions.append(np.random.choice(4,p=probs))
        
        T = float('inf')
        t=0
        
        while True:
            if t<T:
                next_state,reward,done = env.step(actions[t])
                states.append(next_state)
                rewards.append(reward)
                if done: T = t+1
                else:
                    next_probs = get_behavior_probs(Q,next_state,epsilon)
                    next_action = np.random.choice(4,p=next_probs)
                    actions.append(next_action)     
            
            tau = t-n+1
            if tau>=0:
                G=0
                if t+1<T:
                    s_end = states[int(min(t + 1, T))]
                    if t+1>=T:G=0
                    else:
                        a_end =actions[t+1]
                        G = Q[s_end[0],s_end[1],a_end]
                
                upper_k = int(min(t + 1, T))
                lower_k = int(tau)
                
                for k in range(upper_k, lower_k, -1):
                    r = rewards[k]
                    if k == T: G=r
                    else:
                        s_curr = states[k]
                        a_curr = actions[k]
                        r_k = rewards[k]
                        
                        q_val = Q[s_curr[0],s_curr[1],a_curr]
                        
                        q_all = Q[s_curr[0],s_curr[1]]
                        v_bar = np.max(q_all)
                        
                        best_a = np.argmax(q_all)
                        pi_prob = 1.0 if a_curr == best_a else 0.0

                        b_prob = epsilon/4.0
                        if a_curr==best_a:
                            b_prob += (1.0-epsilon)
                        
                        rho = pi_prob/b_prob
                        
                        # ödül güncelleme
                        G = r_k + gamma*((sigma*rho+(1.0-sigma)*pi_prob)*(G-q_val) + v_bar)

                s_tau,a_tau = states[tau],actions[tau]
                Q[s_tau[0],s_tau[1],a_tau] += alpha*(G - Q[s_tau[0],s_tau[1],a_tau])
            
            if tau ==T-1:break
            t+=1
            
        if V_true is not None: 
            errors.append(get_mse(Q,V_true))
            if e in [10, 50, episodes-1]:
                snapshots.append(np.copy(Q))
    
    return Q,errors,snapshots

def run_value_iteration(env, gamma=0.9, theta=1e-4):
    """Hata hesaplamak için gerçek V* değerlerini bulur"""
    V = np.zeros((env.size, env.size))
    print("Referans V* hesaplanıyor (Ground Truth)...")
    while True:
        delta = 0
        for r in range(env.size):
            for c in range(env.size):
                if env.grid[r, c] in [1, 2, 3]: continue
                v = V[r, c]
                # Bellman Optimality Equation (Basitleştirilmiş Simülasyon)
                # Not: Bu tam model-based çözüm değildir, karşılaştırma için yaklaşımdır.
                # Gridworld'deki noise'u tam simüle etmek için daha uzun kod gerekir.
                # Burada sadece hedef mantığını kullanıyoruz.
                possible_vs = []
                for action in range(4): # 4 action
                    # Noise'suz varsayım (Basit referans için)
                    dr, dc = [(-1,0),(1,0),(0,-1),(0,1)][action]
                    nr, nc = max(0,min(r+dr,3)), max(0,min(c+dc,3))
                    if env.grid[nr,nc] == 1: nr, nc = r, c
                    
                    rew = 100 if env.grid[nr,nc]==3 else (-100 if env.grid[nr,nc]==2 else -1)
                    v_next = 0 if env.grid[nr,nc] in [2,3] else V[nr,nc]
                    possible_vs.append(rew + gamma * v_next)
                V[r,c] = max(possible_vs)
                delta = max(delta, abs(v - V[r,c]))
        if delta < theta: break
    return V

if __name__ == "__main__":
    env = GridWorld()
    episodes = 500
    n_step = 3
    
    # 1. Referans Değer (Hata Grafiği İçin)
    V_true = run_value_iteration(env)
    
    print(f"\nAlgoritmalar çalıştırılıyor (n={n_step}, Episodes={episodes})...")
    
    # 2. Algoritmaları Çalıştır
    Q_sarsa, err_sarsa, snaps_sarsa = n_step_sarsa(env, n=n_step, episodes=episodes, V_true=V_true)
    print("n-step Sarsa tamamlandı.")
    
    Q_off, err_off, snaps_off = n_step_off_policy(env, n=n_step, episodes=episodes, V_true=V_true)
    print("n-step Off-policy tamamlandı.")
    
    Q_sigma, err_sigma, snaps_sigma = n_step_q_sigma(env, n=n_step, episodes=episodes, sigma=0.5, V_true=V_true)
    print("n-step Q(sigma) tamamlandı.")
    
    # --- GRAFİK 1: HATA ANALİZİ (KAYDETME) ---
    plt.figure(figsize=(12, 7)) 
    
    plt.plot(err_sarsa, label='n-step Sarsa (On-Policy)', 
             color='tab:blue', linestyle='-', linewidth=4, alpha=0.4)
    
    plt.plot(err_sigma, label='n-step Q(sigma=0.5)', 
             color='tab:green', linestyle='--', linewidth=2, alpha=1.0)

    plt.plot(err_off, label='n-step Off-Policy (IS)', 
             color='tab:orange', linestyle='-.', linewidth=1.5, alpha=0.9)
    
    plt.yscale('log')
    plt.title(f'Öğrenme Hızı Karşılaştırması (n={n_step})', fontsize=14)
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Hata (MSE - Log Scale)', fontsize=12)
    plt.ylim(bottom=min(min(err_sarsa), min(err_sigma))*0.9, top=100000) 
    
    plt.legend(fontsize=12)
    plt.grid(True, which="both", ls="-", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("6_n-stepTD/nstep_karsilastirma_error.png", dpi=300)
    print("Hata grafiği '6_n-stepTD/nstep_karsilastirma_error.png' olarak kaydedildi.")
    
    # --- GRAFİK 2: EVRİM HARİTALARI (KAYDETME) ---
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    
    methods = [
        ("n-step Sarsa", snaps_sarsa),
        ("n-step Off-Policy", snaps_off),
        ("n-step Q(sigma)", snaps_sigma)
    ]
    cols_titles = ["Başlangıç (Ep 10)", "Gelişim (Ep 50)", "Sonuç (Ep 500)"]
    
    for row_idx, (method_name, snapshots) in enumerate(methods):
        for col_idx, Q_snap in enumerate(snapshots):
            if col_idx >= 3: break # Güvenlik
            ax = axes[row_idx, col_idx]
            
            # Isı haritası (Arka plan)
            V_map = np.max(Q_snap, axis=2)
            im = ax.imshow(V_map, cmap='RdYlGn')
            
            # Draw Annotations (Yardımcı Fonksiyon)
            draw_annotations(ax, env, Q_snap)
            
            # Başlıklar
            if row_idx == 0:
                ax.set_title(f"{method_name}\n{cols_titles[col_idx]}", fontsize=12)
            else:
                if col_idx == 1: ax.set_title(method_name, fontsize=12)
                
            ax.axis('off')

    plt.suptitle(f"n-step Yöntemlerin Evrimi (n={n_step})", fontsize=16)
    plt.tight_layout()
    plt.savefig("6_n-stepTD/nstep_evrim.png", dpi=300)
    print("Evrim grafiği '6_n-stepTD/nstep_evrim.png' olarak kaydedildi.")
    
    plt.show()

