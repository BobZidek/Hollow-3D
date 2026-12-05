"""
HOLLOW - shared configuration and data tables.
"""

# ------------------------------------------------------------------
# DISPLAY
# ------------------------------------------------------------------

WIDTH, HEIGHT = 1920, 1200        # screen (16:10)
RW, RH = 320, 200                 # internal 3D render (exactly 1/6 of screen)
PROJ = RW * 9 // 16               # vertical focal length; keeps proportions
UI = HEIGHT // 600                # HUD / menu scale (layout is 960 x 600)
FULLSCREEN = True                 # F11 toggles in game
FPS = 60
TITLE = "HOLLOW"

# ------------------------------------------------------------------
# RENDERER
# ------------------------------------------------------------------

TEX = 64
PLANE = 0.72                      # camera plane length (FOV ~ 72 deg)
MAX_STEPS = 96
SPRITE_MAX_DEPTH = 26.0

# wall ids stored in the level grid (0 = empty)
W_CONCRETE = 1
W_TILES = 2
W_METAL = 3
W_BRICK = 4
W_LOCKER = 5
W_ELEV_OFF = 6
W_ELEV_ON = 7
W_BLOOD = 8
W_WRITING = 9
W_PIPES = 10
N_WALLS = 11                      # array size (index 0 unused)

F_CONCRETE, F_TILES, F_GRATE = 0, 1, 2
C_PANELS, C_CONCRETE = 0, 1

# ------------------------------------------------------------------
# PLAYER
# ------------------------------------------------------------------

WALK_SPEED = 1.9
SPRINT_SPEED = 3.3
CROUCH_SPEED = 1.0
TURN_SPEED = 2.6
PLAYER_R = 0.22
CAM_STAND = 0.50
CAM_CROUCH = 0.30

# noise radii (world units) - how far monsters can hear you
NOISE_WALK = 4.5
NOISE_RUN = 11.0
NOISE_TORCH = 2.0
NOISE_PICKUP = 3.0
NOISE_LOCKER = 5.0
NOISE_GASP = 9.0
NOISE_FLARE = 6.0
NOISE_ELEVATOR = 22.0

# ------------------------------------------------------------------
# AUDIO
# ------------------------------------------------------------------

SR = 44100
RESERVED = 10                     # reserved mixer channels for loops

# ------------------------------------------------------------------
# NOTES FOUND IN THE FACILITY
# ------------------------------------------------------------------

NOTES = [
    "Day 3. The lift only goes down. Nobody remembers installing "
    "the lower floors. There are always more of them.",
    "It does not see well in the dark. But a torch beam carries "
    "for a long way down a corridor. Think before you light it.",
    "DO NOT RUN. It hears running from the other end of the floor. "
    "Walk. Crouch if you can.",
    "The lockers saved me twice. Hold your breath when it comes "
    "close. It listens for breathing.",
    "Marta swears the white one only moves when nobody is looking "
    "at it. I laughed. I am not laughing now.",
    "The crawling thing has no eyes. It follows sound. A burning "
    "flare drives it mad - it goes straight for the hiss.",
    "Counted the fuses again. The elevator wants all of them "
    "before it will move. Of course it does.",
    "If you hear your heart in your ears, it is already close. "
    "Do not look back. Find a locker.",
    "Sublevel 9. The walls are warm. I hear whispering in the "
    "pipes, and it knows my name.",
    "Batteries are scarce below 5. Keep the torch off when you "
    "can stand the dark.",
    "It screamed when it saw me. Then everything went quiet. "
    "Quiet is worse.",
    "The old charms still work. I watched it recoil from one. "
    "Only once, though. Only once.",
    "Pills keep the shadows away for a while. The shadows are "
    "not real. I keep telling myself the shadows are not real.",
    "Elevator noise carries. When you call it, they ALL come. "
    "Be ready to wait for the doors.",
    "I found my own handwriting on a wall three floors down. "
    "I have never been down there.",
    "Whatever you do, do not stop moving downwards. The floors "
    "above are gone. I checked.",
    "There's a trick: turn around fast (SPACE). Sometimes it is "
    "right behind you. Sometimes that helps.",
]

WALL_WORDS = ["RUN", "HIDE", "IT HEARS", "NO EXIT", "DONT RUN", "DOWN",
              "HELP", "LOOK", "13", "SHH", "BEHIND"]
