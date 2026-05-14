import matplotlib
matplotlib.use('Agg')  # Важно: без GUI
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple

def plot_training_results(rewards_per_episode: List[float], 
                          success_rates: List[float],
                          epsilon_values: List[float]):
    """Построение графиков результатов обучения"""
    if len(rewards_per_episode) == 0:
        print("Нет данных для построения графиков")
        return
    
    print("Сохранение графиков...")
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # График наград
    axes[0].plot(rewards_per_episode, color='blue', alpha=0.6, linewidth=1)
    axes[0].set_title('Rewards per Episode', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].grid(True, alpha=0.3)
    
    # График успешных прохождений
    axes[1].plot(success_rates, color='green', alpha=0.7, linewidth=1)
    axes[1].set_title('Success Rate per Episode', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Success')
    axes[1].set_ylim([-0.1, 1.1])
    axes[1].grid(True, alpha=0.3)
    
    # График epsilon
    axes[2].plot(epsilon_values, color='purple', linewidth=2)
    axes[2].set_title('Epsilon Decay', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Epsilon')
    axes[2].set_ylim([-0.05, 1.05])
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    print("Графики сохранены как 'training_results.png'")

def visualize_path(maze: np.ndarray, path: List[Tuple[int, int]], 
                   start: Tuple[int, int], goal: Tuple[int, int]):
    """Визуализация найденного пути"""
    if len(path) == 0:
        print("Путь не найден")
        return
    
    print("Сохранение визуализации пути...")
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    maze_viz = np.zeros((maze.shape[0], maze.shape[1], 3))
    
    for i in range(maze.shape[0]):
        for j in range(maze.shape[1]):
            if maze[i, j] == 1:
                maze_viz[i, j] = [0, 0, 0]
            else:
                maze_viz[i, j] = [1, 1, 1]
    
    maze_viz[start[0], start[1]] = [0, 1, 0]
    maze_viz[goal[0], goal[1]] = [1, 0, 0]
    
    if path:
        for y, x in path:
            if (y, x) != start and (y, x) != goal:
                maze_viz[y, x] = [0, 0, 1]
    
    ax.imshow(maze_viz, interpolation='nearest')
    ax.set_title('Best Found Path', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('best_path.png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    print("Визуализация пути сохранена как 'best_path.png'")