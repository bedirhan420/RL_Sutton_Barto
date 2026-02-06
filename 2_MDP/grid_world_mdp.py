import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

class GridWorldMDP:
    def __init__(self,size=4):
        self.size = size
        self.grid = np.zeros((size,size))
        
        # Ortam Kurulumu
        self.grid[1, 1] = 1 # Duvar
        self.grid[1, 3] = 2 # Tuzak (Kötü Son)
        self.grid[3, 3] = 3 # Hazine (İyi Son)
        
        self.gamma = 0.9
        self.noise = 0.2
        
        self.agent_pos = (0,0)
    
    def reset(self):
        self.agent_pos = (0, 0)
        return self.agent_pos

    def get_transition_probs(self, state, action):
        """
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
    
    def step(self,action):
        """
        Ortamda bir adım at.
        MDP olasılıklarına göre bir sonuç üretir.
        """
        
        transitions = self.get_transition_probs(self.agent_pos,action)
        
        probs = [t[0] for t in transitions]
        indices = np.arange(len(transitions))
        chosen_idx = np.random.choice(indices,p=probs)
        
        prob,next_state,reward = transitions[chosen_idx]
        
        self.agent_pos = next_state
        done = (self.grid[next_state] in [2,3])
        
        return next_state,reward,done,prob
    
def calculate_return(rewards, gamma=0.9):
    """
    Gt = R_t+1 + gamma * R_t+2 + gamma^2 * R_t+3 ...
    """
    G=0
    for r in reversed(rewards):
        G = r + gamma*G
    return G

def visualize_trajectory(env, path, rewards_history, G):
    """
    GridWorld üzerindeki engelleri, hedefleri ve ajanın izlediği yolu çizer.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 1. ORTAMI RENKLENDİRME
    # 0:Beyaz(Boş), 1:Gri(Duvar), 2:Kırmızı(Tuzak), 3:Yeşil(Hazine)
    cmap = colors.ListedColormap(['white', 'gray', 'salmon', 'lightgreen'])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = colors.BoundaryNorm(bounds, cmap.N)
    
    ax.imshow(env.grid, cmap=cmap, norm=norm)

    ax.grid(which='major', axis='both', linestyle='-', color='k', linewidth=1)
    ax.set_xticks(np.arange(-0.5, env.size, 1))
    ax.set_yticks(np.arange(-0.5, env.size, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    for r in range(env.size):
        for c in range(env.size):
            if env.grid[r, c] == 1:
                ax.text(c, r, 'DUVAR', ha='center', va='center', color='white', fontweight='bold')
            elif env.grid[r, c] == 2:
                ax.text(c, r, 'TUZAK\n(-100)', ha='center', va='center', color='darkred', fontweight='bold')
            elif env.grid[r, c] == 3:
                ax.text(c, r, 'HAZİNE\n(+100)', ha='center', va='center', color='darkgreen', fontweight='bold')

   
    rows = [p[0] for p in path]
    cols = [p[1] for p in path]
    
    ax.plot(cols, rows, marker='o', color='blue', linewidth=3, markersize=10, label='İzlenen Yol')
    
    ax.plot(cols[0], rows[0], marker='*', color='gold', markersize=20, markeredgecolor='black', label='Başlangıç')
    
    if env.grid[rows[-1], cols[-1]] in [2, 3]:
        ax.plot(cols[-1], rows[-1], marker='X', color='black', markersize=15, label='Bitiş')

    for i, (r, c) in enumerate(path):
        ax.text(c + 0.1, r - 0.1, str(i), color='blue', fontweight='bold', fontsize=12)

    plt.title(f"MDP Simülasyonu\nToplam Return (G): {G:.2f}", fontsize=14)
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    
    plt.tight_layout()
    plt.savefig("2_MDP/mdp_gridworld.png", dpi=300, bbox_inches='tight')
    print("Grafik 'mdp_gridworld.png' olarak kaydedildi.")
    plt.show()

if __name__ == "__main__":
    env = GridWorldMDP(size=4)
    state = env.reset()
    
    print("--- MDP SİMÜLASYONU BAŞLIYOR ---")
    print("Policy : Robot 'Hep Sağa (3)' gitmek istiyor ama zemin kaygan...")
    print(f"Başlangıç: {state}")
    
    rewards_history = []
    path = [state]
    
    for i in range(5):
        action = np.random.randint(0,4)
        next_state, reward, done, prob = env.step(action)
        
        print(f"\nAdım {i+1}:")
        print(f"  İstenen Hareket: SAĞ")
        print(f"  Gerçekleşen Olasılık: %{prob*100:.0f}")
        print(f"  Yeni Konum: {next_state}")
        print(f"  Ödül: {reward}")
        
        rewards_history.append(reward)
        path.append(next_state)
        state = next_state
        
        if done:
            print("  OYUN BİTTİ (Hazine veya Tuzak)")
            break
            
    G = calculate_return(rewards_history, env.gamma)
    
    print("\nGörselleştirme yapılıyor...")
    visualize_trajectory(env, path, rewards_history, G)
    
    print(f"\n--- SONUÇ ---")
    print(f"Toplanan Ödüller: {rewards_history}")
    print(f"Hesaplanan Return (G_0): {G:.2f}")
    print("(Gelecekteki ödüller gamma ile çarpılarak bugüne indirgendi)")