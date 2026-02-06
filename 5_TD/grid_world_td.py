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

# on policy td learning (SARSA)
def sarsa(env,episodes,alpha=0.1,gamma=0.9,epsilon=0.1,V_true=None):
    """
    Sarsa (On-Policy TD Control) - (Sutton & Barto Section 6.4)

    Initialize Q(s, a), for all s in S, a in A(s), arbitrarily, and Q(terminal-state, .) = 0
    Repeat (for each episode):
        Initialize S
        Choose A from S using policy derived from Q (e.g., epsilon-greedy)
        Repeat (for each step of episode):
            Take action A, observe R, S'
            Choose A' from S' using policy derived from Q (e.g., epsilon-greedy)
            Q(S, A) <- Q(S, A) + alpha * [R + gamma * Q(S', A') - Q(S, A)]
            S <- S'; A <- A'
        until S is terminal
    """
    Q = np.zeros((env.size,env.size,4))
    errors = []
    snapshots = []
    
    for e in range(episodes):
        state = env.reset()
        
        # epsilon greedy eylem seçimi (A from S)
        if np.random.rand()<epsilon:
            action = np.random.randint(4)
        else:
            action = np.argmax(Q[state[0],state[1]])
        
        done = False
        while not done:
            # A aksiyonunu uygula Ödül (R) ve Sonraki durumu (S') gözlemle
            next_state, reward, done = env.step(action)
            
            # epsilon greedy eylem seçimi (A' from S')
            if np.random.rand()<epsilon:
                next_action = np.random.randint(4)
            else:
                next_action = np.argmax(Q[next_state[0],next_state[1]])
            
            # Q(S',A') hesapla
            q_next = Q[next_state[0],next_state[1],next_action] if not done else 0
            
            # "Q(S, A) <- Q(S, A) + alpha * [R + gamma * Q(S', A') - Q(S, A)]"
            target = reward + gamma*q_next
            Q[state[0],state[1],action] += alpha*(target -  Q[state[0],state[1],action])
            
            # S<-S' , A<-A'
            state = next_state
            action = next_action
        
        if V_true is not None:
            errors.append(get_mse(Q,V_true))
            if e in [10,50,episodes-1]:
                snapshots.append(np.copy(Q))
    
    return Q, errors, snapshots

# off policy td learning (Q-Learning)
def q_learning(env, episodes, alpha=0.1, gamma=0.9, epsilon=0.1, V_true=None):
    """
    Q-Learning (Off-Policy TD Control) - (Sutton & Barto Section 6.5)

    Initialize Q(s, a), for all s in S, a in A(s), arbitrarily, and Q(terminal-state, .) = 0
    Repeat (for each episode):
        Initialize S
        Repeat (for each step of episode):
            Choose A from S using policy derived from Q (e.g., epsilon-greedy)
            Take action A, observe R, S'
            Q(S, A) <- Q(S, A) + alpha * [R + gamma * max_a Q(S', a) - Q(S, A)]
            S <- S'
        until S is terminal
    """
    
    Q =  np.zeros((env.size,env.size,4))
    errors = []
    snapshots = []
    
    for e in range(episodes):
        state = env.reset()
        
        done = False
        while not done:
            # epsilon greedy eylem seçimi (A from S)
            if np.random.rand()<epsilon:
                action = np.random.randint(4)
            else:
                action = np.argmax(Q[state[0],state[1]])
                    
            # A aksiyonunu uygula Ödül (R) ve Sonraki durumu (S') gözlemle
            next_state, reward, done = env.step(action)
            
            # max_a Q(S',a) (target policy - greedy)
            best_next_val = np.max(Q[next_state[0],next_state[1]]) if not done else 0
            
            # "Q(S, A) <- Q(S, A) + alpha * [R + gamma * max_a Q(S', a) - Q(S, A)]"
            target = reward + gamma*best_next_val
            Q[state[0],state[1],action] += alpha*(target - Q[state[0],state[1],action])
            
            #S<-S'
            state = next_state
        
        if V_true is not None:
            errors.append(get_mse(Q,V_true))
            if e in [10,50,episodes-1]:
                snapshots.append(np.copy(Q))
    
    return Q, errors, snapshots

def value_iteration_for_ref(env, gamma=0.9, theta=1e-5):
    V = np.zeros((env.size, env.size))
    # Ortam fiziğini simüle eden (Noise=0.2) manuel VI hesabı
    # %85 istenen, %5 diğerleri (Basitleştirilmiş simülasyon)
    prob_target = 0.85
    prob_noise = 0.05
    print("Referans V* hesaplanıyor...")
    while True:
        delta = 0
        for r in range(env.size):
            for c in range(env.size):
                if env.grid[r, c] in [1, 2, 3]: continue
                vals = []
                for action in range(4):
                    v_a = 0
                    for actual in range(4):
                        prob = prob_target if actual == action else prob_noise
                        dr, dc = [(-1,0),(1,0),(0,-1),(0,1)][actual]
                        nr, nc = max(0,min(r+dr,3)), max(0,min(c+dc,3))
                        if env.grid[nr,nc] == 1: nr, nc = r, c
                        rew = 100 if env.grid[nr,nc]==3 else (-100 if env.grid[nr,nc]==2 else -1)
                        v_next = 0 if env.grid[nr,nc] in [2,3] else V[nr,nc]
                        v_a += prob * (rew + gamma * v_next)
                    vals.append(v_a)
                best = max(vals)
                delta = max(delta, abs(best - V[r,c]))
                V[r,c] = best
        if delta < theta: break
    return V

if __name__ == "__main__":
    env = GridWorld(size=4)
    V_true = value_iteration_for_ref(env)
    
    episodes = 500
    
    print("\n--- Sarsa Çalışıyor ---")
    Q_sarsa, err_sarsa, snaps_sarsa = sarsa(env, episodes, alpha=0.1, epsilon=0.1, V_true=V_true)
    
    print("\n--- Q-Learning Çalışıyor ---")
    Q_qlearn, err_qlearn, snaps_qlearn = q_learning(env, episodes, alpha=0.1, epsilon=0.1, V_true=V_true)
    
    # 1. Hata Grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(err_sarsa, label='Sarsa (On-Policy)')
    plt.plot(err_qlearn, label='Q-Learning (Off-Policy)', alpha=0.7)
    plt.yscale('log')
    plt.title('TD Kontrol Yöntemleri: Sarsa vs Q-Learning')
    plt.xlabel('Episode'); plt.ylabel('Hata (MSE)')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig("5_TD/td_karsilastirma.png")
    
    # 2. Evrim Grafiği
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    titles = ["Başlangıç (Ep 10)", "Gelişim (Ep 50)", f"Sonuç (Ep {episodes})"]
    
    for i, ax in enumerate(axes[0]):
        if i < len(snaps_sarsa):
            im = ax.imshow(np.max(snaps_sarsa[i], axis=2), cmap='RdYlGn')
            draw_annotations(ax, env, snaps_sarsa[i])
            ax.set_title(f"Sarsa: {titles[i]}")
        ax.axis('off')
        
    for i, ax in enumerate(axes[1]):
        if i < len(snaps_qlearn):
            im = ax.imshow(np.max(snaps_qlearn[i], axis=2), cmap='RdYlGn')
            draw_annotations(ax, env, snaps_qlearn[i])
            ax.set_title(f"Q-Learning: {titles[i]}")
        ax.axis('off')

    plt.suptitle("Sarsa vs Q-Learning Evrimi")
    plt.tight_layout()
    plt.savefig("5_TD/td_evrim.png")
    plt.show()
    print("Grafikler kaydedildi.")
            