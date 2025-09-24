import inspect
# from mimic.envs.wrappers import GymWrapper
from mimic.envs.suite.dexman import DEXMAN_DOMAINS
from mimic.envs.suite.dexman_myo import DEXMAN_DOMAINS_MYO


# Find all domains imported.
_DOMAINS = DEXMAN_DOMAINS


def load(domain_name, task_name, task_kwargs=None, environment_kwargs=None, gym_wrap=False):
    if domain_name not in _DOMAINS:
        raise ValueError("Domain {} does not exist!".format(domain_name))

    domain = _DOMAINS[domain_name]
    if task_name not in domain:
        raise ValueError("Task {} does not exist in domain {}".format(task_name, domain_name))

    task_kwargs = {} if task_kwargs is None else task_kwargs
    environment_kwargs = {} if environment_kwargs is None else environment_kwargs
    task_kwargs = dict(task_kwargs, environment_kwargs=environment_kwargs)
    env = domain[task_name](**task_kwargs)
    # env = GymWrapper(env) if gym_wrap else env
    return env

# Find all domains imported.
_DOMAINS_MYO = DEXMAN_DOMAINS_MYO


def load_myo(domain_name, task_name, task_kwargs=None, environment_kwargs=None, gym_wrap=False):
    if domain_name not in _DOMAINS_MYO:
        raise ValueError("Domain {} does not exist!".format(domain_name))

    domain = _DOMAINS_MYO[domain_name]
    if task_name not in domain:
        raise ValueError("Task {} does not exist in domain {}".format(task_name, domain_name))

    task_kwargs = {} if task_kwargs is None else task_kwargs
    environment_kwargs = {} if environment_kwargs is None else environment_kwargs
    task_kwargs = dict(task_kwargs, environment_kwargs=environment_kwargs)
    env = domain[task_name](**task_kwargs)
    # env = GymWrapper(env) if gym_wrap else env
    return env
