import sys
import numpy as np
from PIL import Image
import pygame
import torch
from cnn import Net

net = Net()
net.load_state_dict(torch.load("weights.pt", map_location="cpu", weights_only=True))
net.eval()

pygame.init()
screen = pygame.display.set_mode((470, 324))
pygame.display.set_caption("QWEAFJRENF")
font = pygame.font.SysFont("arial", 96, bold=True)

pad = (22, 22)
sz = 280
canvas = pygame.Surface((sz, sz))
canvas.fill((0, 0, 0))
btn = pygame.Rect(372, 240, 34, 24)

drawing = False
last = None
pred = None

def stroke(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    n = max(abs(dx), abs(dy), 1)
    for i in range(n + 1):
        px = int(p1[0] + dx * i / n)
        py = int(p1[1] + dy * i / n)
        pygame.draw.circle(canvas, (255, 255, 255), (px, py), 10)

def guess():
    global pred
    arr = pygame.surfarray.array3d(canvas)[:, :, 0].T
    ys, xs = np.where(arr > 20)
    if len(ys) == 0:
        pred = None
        return

    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = max(h, w) + max(h, w) // 2
    sq = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    sq[y0:y0 + h, x0:x0 + w] = crop

    small = Image.fromarray(sq).resize((28, 28), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        pred = int(net(x).argmax(1).item())

clock = pygame.time.Clock()

while True:
    space = pygame.key.get_pressed()[pygame.K_SPACE]
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_c:
            canvas.fill((0, 0, 0))
            pred = None
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if btn.collidepoint(ev.pos):
                canvas.fill((0, 0, 0))
                pred = None
            else:
                cx = ev.pos[0] - pad[0]
                cy = ev.pos[1] - pad[1]
                if 0 <= cx < sz and 0 <= cy < sz:
                    drawing = True
                    last = (cx, cy)
                    pygame.draw.circle(canvas, (255, 255, 255), last, 10)
                    guess()
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            drawing = False
            last = None
        elif ev.type == pygame.MOUSEMOTION:
            cx = ev.pos[0] - pad[0]
            cy = ev.pos[1] - pad[1]
            if (drawing or space) and 0 <= cx < sz and 0 <= cy < sz:
                if last is None:
                    last = (cx, cy)
                    pygame.draw.circle(canvas, (255, 255, 255), last, 10)
                else:
                    stroke(last, (cx, cy))
                    last = (cx, cy)
                guess()
            elif not drawing and not space:
                last = None

    screen.fill((242, 242, 245))
    pygame.draw.rect(screen, (60, 60, 60), (pad[0] - 2, pad[1] - 2, sz + 4, sz + 4), 2)
    screen.blit(canvas, pad)
    txt = str(pred) if pred is not None else "-"
    surf = font.render(txt, True, (30, 90, 210))
    screen.blit(surf, surf.get_rect(center=(389, 140)))
    pygame.draw.rect(screen, (220, 45, 45), btn, border_radius=4)
    pygame.display.flip()
    clock.tick(60)
