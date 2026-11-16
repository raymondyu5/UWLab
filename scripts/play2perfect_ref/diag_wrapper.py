"""Run reference train.py (--test) with a step-metrics hook. Prints every 100 policy steps. Reference code untouched."""
import sys, runpy
R = "/home/willhuey/research/play2perfect_ref"
sys.path[:0] = [f"{R}/repo", f"{R}/repo/rl_games", f"{R}/deps"]
st = {"n": 0, "ft": [], "lift": [], "succ": []}

def install():
    import isaacsimenvs.tasks.play.play_env as pe
    orig = pe.log_step_metrics
    def hook(env):
        orig(env)
        st["n"] += 1
        st["ft"].append(env._curr_fingertip_distances.min(dim=1).values.mean().item())
        z = env.object.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        st["lift"].append((z - env._object_init_z).mean().item())
        st["succ"].append(env._successes.float().mean().item())
        if st["n"] % 100 == 0:
            k = lambda a: sum(a[-100:]) / 100
            print(f"[diag] step {st['n']} minFtDist {k(st['ft']):.3f} meanLift {k(st['lift']):.3f} successes {k(st['succ']):.3f} lifted {env._lifted_object.float().mean().item():.2f}", flush=True)
    pe.log_step_metrics = hook

import gymnasium as gym
_make = gym.make
def make(*a, **k):
    install()
    return _make(*a, **k)
gym.make = make
sys.argv = [f"{R}/repo/isaacsimenvs/train.py"] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
