import random
import time
import math
import json
from collections import Counter

# Mobile settings: no input(), no external packages.
GENERATIONS = 12
POPULATION = 6
TRAIN = 180
TEST = 30
SPEED = 0
WATCH = True
MAX_TURNS = 35
SEED = 42  # None for a different experiment each run
random.seed(SEED)
ACTIONS = ['공격', '강공격', '방어', '치유', '강화']
N = len(ACTIONS)


def log(s, watch=False):
    print(s, flush=True)
    if watch and SPEED > 0:
        time.sleep(SPEED)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def bucket(x):
    return min(3, max(0, int(x * 4)))


def options(mana):
    return range(N) if mana else range(3)


class Brain:
    def __init__(self, role, genes=None, q=None):
        self.role = role
        # Genes: damage reward, damage taken penalty, healing reward, buff reward
        self.genes = genes or ([1.4, .5, .3, .5] if role == 0 else [.5, 1.0, 1.5, 1.2])
        self.q = {} if q is None else q

    def choose(self, s, eps):
        valid = list(options(s[2]))
        if random.random() < eps:
            return random.choice(valid)
        row = self.q.get(s, [0.] * N)
        best = max(row[a] for a in valid)
        return random.choice([a for a in valid if row[a] == best])

    def learn(self, s, a, r, ns, done):
        row = self.q.setdefault(s, [0.] * N)
        future = 0 if done else max(self.q.get(ns, [0.] * N)[i] for i in options(ns[2]))
        row[a] += .15 * (r + .94 * future - row[a])

    def clone(self, mutate=False):
        genes = self.genes[:]
        q = {s: v[:] for s, v in self.q.items()}
        if mutate:
            genes = [clamp(g * random.uniform(.8, 1.2), .1, 3.) for g in genes]
            for row in q.values():
                for i in range(N):
                    if random.random() < .08:
                        row[i] += random.gauss(0, 2)
        return Brain(self.role, genes, q)


class Unit:
    def __init__(self, name, hp, power):
        self.name = name
        self.maxhp = self.hp = hp
        self.power = power
        self.mana = 4
        self.buff = 0


def fraction(units):
    return sum(u.hp for u in units) / sum(u.maxhp for u in units)


def state(unit, team, enemies, threat):
    # Identical state/action meanings for heroes and boss enable policy inheritance.
    return (bucket(fraction(team)), bucket(fraction(enemies)),
            int(unit.mana > 0), bucket(unit.hp / unit.maxhp),
            int(unit.buff > 0), int(threat))


def duel(pair, boss, eps=.1, learn_heroes=True, learn_boss=True, watch=False):
    heroes = [Unit('검사', 100, 19), Unit('지원가', 100, 14)]
    king = Unit('마왕', 235, 29)
    units = heroes + [king]
    counts = [Counter(), Counter(), Counter()]
    prev_threat = [False, False]
    for turn in range(1, MAX_TURNS + 1):
        pattern = ((turn - 1) // 3) % 2
        brains = pair + [boss[pattern]]
        active = [i for i, u in enumerate(units) if u.hp > 0]
        states = {}; acts = {}; dealt = [0.] * 3; healed = [0.] * 3; boosted = [0.] * 3
        old = [u.hp for u in units]
        for i in active:
            team, foes = (heroes, [king]) if i < 2 else ([king], heroes)
            states[i] = state(units[i], team, foes, prev_threat[int(i == 2)])
            acts[i] = brains[i].choose(states[i], eps)
            counts[i][ACTIONS[acts[i]]] += 1
        # Simultaneous action selection; support effects resolve before damage.
        for i in active:
            u = units[i]; a = acts[i]
            allies = [h for h in heroes if h.hp > 0] if i < 2 else [king]
            if a == 3:
                u.mana -= 1
                target = min(allies, key=lambda x: x.hp / x.maxhp)
                amount = min(target.maxhp - target.hp, 30 if i < 2 else (36 if pattern else 26))
                target.hp += amount; healed[i] = amount
            elif a == 4:
                u.mana -= 1
                target = (heroes[0] if heroes[0].hp > 0 else u) if i < 2 else king
                if target.buff == 0:
                    target.buff = 3; boosted[i] = 1
        damage = [0.] * 3
        hits = []
        for i in active:
            u = units[i]; a = acts[i]
            if a not in (0, 1):
                continue
            if a == 1 and random.random() > .68:
                continue
            targets = [2] if i < 2 else [j for j in (0, 1) if j in active]
            target = random.choice(targets)
            d = u.power * random.uniform(.85, 1.15) * (1.85 if a == 1 else 1)
            if u.buff: d *= 1.45
            if i == 2 and pattern == 0: d *= 1.12
            if acts[target] == 2: d *= .28
            hits.append((i, target, max(1, int(d))))
        # Credit actual damage without overkill; simultaneous damage still applies.
        for i, j, d in hits:
            actual = min(d, max(0, units[j].hp - damage[j]))
            damage[j] += actual; dealt[i] += actual
        for i in active:
            units[i].hp = max(0, units[i].hp - damage[i])
            units[i].buff = max(0, units[i].buff - 1)
        hero_dead = all(h.hp <= 0 for h in heroes)
        king_dead = king.hp <= 0
        outcome = 0
        if king_dead and not hero_dead: outcome = 1
        elif hero_dead and not king_dead: outcome = -1
        done = hero_dead or king_dead or turn == MAX_TURNS
        threats = [acts.get(2) in (0, 1), any(acts.get(j) in (0, 1) for j in (0, 1))]
        for i in active:
            team, foes = (heroes, [king]) if i < 2 else ([king], heroes)
            ns = state(units[i], team, foes, threats[int(i == 2)])
            g = brains[i].genes
            # Shared team outcome plus role-specific reward shaping.
            r = -1 + g[0]*dealt[i]/5 - g[1]*damage[i]/5 + g[2]*healed[i]/5 + g[3]*boosted[i]*2
            if i < 2: r += sum(dealt[:2])/18 - sum(damage[:2])/25
            terminal = done or units[i].hp <= 0
            if done: r += (70*outcome if i < 2 else -70*outcome) if outcome else -15
            elif units[i].hp <= 0: r -= 25
            if (i < 2 and learn_heroes) or (i == 2 and learn_boss):
                # Boss next action may use the other pattern. Bootstrap from that head.
                if i == 2 and not terminal and (turn // 3) % 2 != pattern:
                    row = brains[i].q.setdefault(states[i], [0.] * N)
                    future = max(boss[(turn // 3)%2].q.get(ns, [0.] * N)[a] for a in options(ns[2]))
                    a = acts[i]; row[a] += .15*(r + .94*future - row[a])
                else:
                    brains[i].learn(states[i], acts[i], r, ns, terminal)
        prev_threat = threats
        if watch:
            print('@EVENT '+json.dumps({'type':'turn','turn':turn,'pattern':pattern,'hp':[round(u.hp,1) for u in units],'maxhp':[u.maxhp for u in units],'mana':[u.mana for u in units],'actions':[ACTIONS[acts[i]] if i in active else '-' for i in range(3)]},ensure_ascii=False),flush=True)
            moves = ' / '.join(f'{ACTIONS[acts[i]] if i in active else "-"}:{int(units[i].hp)}' for i in range(3))
            log(f'{turn:02d}턴 '+('파괴' if pattern == 0 else '수호')+' | '+moves, True)
        if done:
            return outcome, fraction(heroes)-fraction([king]), counts


def merge(pair):
    result = []
    for pattern in (0, 1):
        w = .7 if pattern == 0 else .3
        a, b = pair
        q = {}
        for s in a.q.keys() | b.q.keys():
            if s not in a.q: q[s] = b.q[s][:]
            elif s not in b.q: q[s] = a.q[s][:]
            else: q[s] = [w*x+(1-w)*y for x,y in zip(a.q[s], b.q[s])]
        genes = [w*x+(1-w)*y for x,y in zip(a.genes,b.genes)]
        result.append(Brain(pattern, genes, q))
    return result


def fresh():
    return [[Brain(0).clone(True), Brain(1).clone(True)] for _ in range(POPULATION)]


def assess(pair, boss):
    wins = draws = 0; margin = 0
    # Evaluation does not update either side.
    for _ in range(TEST):
        o, m, _ = duel(pair,boss,0,False,False)
        wins += o == 1; draws += o == 0; margin += m
    return (wins + .25*draws + .1*margin/TEST, wins, draws)


def main():
    boss = [Brain(0), Brain(1)]
    dynasty = 1; population = fresh()
    log('=== 협동 진화 RPG: 마왕의 계승 ===')
    for gen in range(1, GENERATIONS+1):
        log(f'\n=== 세대 {gen} | 제 {dynasty}대 마왕 ===')
        print('@EVENT '+json.dumps({'type':'generation','generation':gen,'dynasty':dynasty}),flush=True)
        # Round-robin training prevents one pair from getting all early fights.
        for episode in range(TRAIN):
            eps = max(.08, .85*(1-episode/TRAIN))
            order = list(range(POPULATION)); random.shuffle(order)
            for i in order:
                duel(population[i], boss, eps, True, True)
        ranking = sorted([(assess(p,boss),i) for i,p in enumerate(population)], reverse=True)
        score,wins,draws = ranking[0][0]
        elite = population[ranking[0][1]]
        print('@EVENT '+json.dumps({'type':'evaluation','generation':gen,'wins':wins,'draws':draws,'test':TEST,'states':[len(elite[0].q),len(elite[1].q)],'genes':[b.genes for b in elite]}),flush=True)
        log(f'평가 {wins}승/{TEST}전, {draws}무 | 학습 상태 {len(elite[0].q)}/{len(elite[1].q)}')
        if WATCH:
            log('관전: 행동:HP 순서 = 검사 / 지원가 / 마왕')
        outcome, _, counts = duel(elite, boss, 0, False, False, WATCH)
        print('@EVENT '+json.dumps({'type':'outcome','generation':gen,'outcome':outcome,'actions':[dict(c) for c in counts]}),flush=True)
        if outcome == 1:
            boss = merge(elite); dynasty += 1
            population = fresh()
            log(f'용사 승리! {dynasty}대 마왕 탄생')
        else:
            log('마왕 방어 성공' if outcome == -1 else '무승부: 마왕 유지')
            parents = [population[i] for _,i in ranking[:2]]
            population = [[b.clone() for b in parents[0]]]
            while len(population) < POPULATION:
                # Role-wise crossover plus mutation; independent tables in every child.
                population.append([random.choice(parents)[r].clone(True) for r in (0,1)])

    log(f'\n종료: {GENERATIONS}세대 / 마왕 교체 {dynasty-1}회 / 현 마왕 {dynasty}대')

if __name__ == '__main__':
    main()
