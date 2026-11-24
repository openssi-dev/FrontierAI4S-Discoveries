"""Share identical physical calculations within one case, never model forecasts."""


class RecordedSolver:
    def __init__(self, operator, tape):
        self.operator, self.tape = operator, tape
        self.physical_name = type(operator).__name__

    def step(self, state):
        value = self.operator.step(state)
        self.tape['solver_states'].append(value.detach().clone())
        return value


class ReplayedSolver:
    def __init__(self, tape):
        self.tape, self.position = tape, 0
        self.physical_name = tape['solver_name']

    def step(self, state):
        assert self.position < len(self.tape['solver_states'])
        value = self.tape['solver_states'][self.position]
        self.position += 1
        return value


def shared_solver(tape, create):
    if tape is None:
        return create()
    if 'solver_name' not in tape:
        operator = create()
        tape['solver_name'] = type(operator).__name__ if operator is not None else None
        tape['solver_states'] = []
        return RecordedSolver(operator, tape) if operator is not None else None
    return ReplayedSolver(tape) if tape['solver_name'] is not None else None


def shared_kinetic(tape, create):
    if tape is None:
        return create()
    if 'kinetic_forecast' not in tape:
        value = create()
        tape['kinetic_forecast'] = value.detach().clone()
        return value
    return tape['kinetic_forecast']


def shared_initial_state(tape, create):
    """One common context encoder, evaluated for every case/shift/channel chunk."""
    if tape is None:
        return create()
    if 'initial_state_coefficients' not in tape:
        tape['initial_state_coefficients'] = create().detach().clone()
    return tape['initial_state_coefficients']
