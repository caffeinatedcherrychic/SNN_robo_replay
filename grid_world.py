import pygame
import numpy as np

class GridWorld:
    def __init__(self, grid_size=(20, 20), render=True):
        self.grid_size = grid_size
        self.agent_pos = self.get_random_pos()
        self.target_theta = self.get_random_angle()
        self.goal_pos = self.get_random_pos()

        self.home_pos = self.agent_pos.copy()
        self.default_theta = self.target_theta
        self.prev_pos = self.agent_pos.copy()

        self.running = True
        self.random_walk = False
        self.reward = 0

        self.curr_trial = 1

        if render:
            pygame.init()

            # render config
            self.bg_color = (240, 240, 240)
            self.grid_color = (200, 200, 200)
            self.agent_color = (0, 120, 215)
            self.goal_color = (255, 50, 50)
            self.wall_color = (100, 100, 100)
            self.text_color = (0, 0, 0)
            self.cell_size = 1000 / self.grid_size[0]
            self.status_bar_height = 50
            self.window_width = self.grid_size[1] * self.cell_size
            self.window_height = self.grid_size[0] * self.cell_size + self.status_bar_height

            # Cell size calculated to fit into fixed window

            self.font = pygame.font.SysFont("Arial", 24)
            self.screen = pygame.display.set_mode((self.window_width, self.window_height))
            pygame.display.set_caption("GridWorld")

        # stats
        self.move_count = 0

    def move_agent(self, direction):
        new_pos = self.agent_pos.copy()

        orientation = self.target_theta / 90

        # 0: up, 1: right, 2: down, 3: left
        if orientation == 0:  # right
            new_pos[0] += 1 * direction
        elif orientation == 1:  # up
            new_pos[1] -= 1 * direction
        elif orientation == 2:  # left
            new_pos[0] -= 1 * direction
        elif orientation == 3:  # down
            new_pos[1] += 1 * direction

        # checking boundries
        if new_pos[0] < 0 or new_pos[0] >= self.grid_size[0] or new_pos[1] < 0 or new_pos[1] >= self.grid_size[1]:
            return False
        self.agent_pos = new_pos
        self.move_count += 1
        return True

    def turn_agent(self, direction):
        self.target_theta = (self.target_theta - (direction * 90)) % 360

    def check_goal(self):
        """
        Check if agent reached the goal.
        """
        return False if self.goal_pos is None else np.array_equal(self.agent_pos, self.goal_pos)

    def reset(self):
        self.agent_pos = self.home_pos.copy()
        self.target_theta = self.default_theta
        self.move_count = 0

    def render(self):
        self.screen.fill(self.bg_color)

        # Draw status bar
        pygame.draw.rect(self.screen, (220, 220, 220), (0, 0, self.window_width, self.status_bar_height))

        # Draw grid lines below the status bar
        for x in range(self.grid_size[0] + 1):
            pygame.draw.line(
                self.screen,
                self.grid_color,
                (x * self.cell_size, self.status_bar_height),
                (x * self.cell_size, self.status_bar_height + self.window_height),
            )
        for y in range(self.grid_size[1] + 1):
            pygame.draw.line(
                self.screen,
                self.grid_color,
                (0, self.status_bar_height + y * self.cell_size),
                (self.grid_size[0] * self.cell_size, self.status_bar_height + y * self.cell_size),
            )

        # Draw goal
        if self.goal_pos is not None:
            pygame.draw.rect(
                self.screen,
                self.goal_color,
                pygame.Rect(
                    self.goal_pos[0] * self.cell_size + 10,
                    self.status_bar_height + self.goal_pos[1] * self.cell_size + 10,
                    self.cell_size - 20,
                    self.cell_size - 20,
                ),
            )
        # Draw agent
        center_x = (self.agent_pos[0] + 0.5) * self.cell_size
        center_y = self.status_bar_height + (self.agent_pos[1] + 0.5) * self.cell_size
        radius = self.cell_size // 3
        pygame.draw.circle(self.screen, self.agent_color, (center_x, center_y), radius)

        # Calculate arrowhead points based on orientation (in degrees)
        angle_rad = np.radians(self.target_theta)  # Convert to radians
        arrow_length = radius * 0.8

        # Arrow tip point
        tip_x = center_x + arrow_length * np.cos(angle_rad)
        tip_y = center_y - arrow_length * np.sin(angle_rad)  # Negative because pygame y increases downward

        # Arrow base points (slightly inset from circle edge)
        base_length = radius * 0.3
        base_x1 = center_x + base_length * np.cos(angle_rad + np.pi / 2)
        base_y1 = center_y - base_length * np.sin(angle_rad + np.pi / 2)
        base_x2 = center_x + base_length * np.cos(angle_rad - np.pi / 2)
        base_y2 = center_y - base_length * np.sin(angle_rad - np.pi / 2)

        # Draw the arrow
        pygame.draw.polygon(
            self.screen,
            (255, 255, 255),  # White arrow
            [(tip_x, tip_y), (base_x1, base_y1), (base_x2, base_y2)],
        )

        # Display status
        status_text = f"Trial No.: {self.curr_trial} | Agent: {self.agent_pos} | Theta : {self.target_theta}"
        if self.check_goal():
            status_text += " - REACHED GOAL!"
        text_surface = self.font.render(status_text, True, self.text_color)
        self.screen.blit(text_surface, (10, 10))  # Inside status bar
        pygame.display.flip()

    def is_running(self):
        return self.running

    def update(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                self.running = False

    def get_random_pos(self):
        border_width = max(self.grid_size[0] // 10, 1)
        return np.random.randint(border_width, self.grid_size[0] - border_width, size=2)

    def get_random_angle(self):
        return np.random.choice([0, 90, 180, 270])

    def is_random_walking(self):
        return "Random Walking" if self.random_walk else "Not Random Walking"
