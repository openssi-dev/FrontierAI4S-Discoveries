"""tokamak-policy/v1 resident process: shape/vertical/Ip controller (NumPy only)."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ctl import Ctl  # noqa: E402

PROTOCOL = "tokamak-policy/v1"


class Controller(Ctl):
    def __init__(self):
        super().__init__(**json.loads((HERE / "candidate.json").read_text()))


def main():
    ctl = Controller()
    loads, dumps = json.loads, json.dumps
    out = sys.stdout
    last = [0.0] * 12
    for line in sys.stdin:
        req = loads(line)
        if req.get("protocol") != PROTOCOL:
            raise SystemExit("unsupported protocol")
        reply = {"request_id": req["request_id"]}
        op = req["op"]
        if op == "act":
            try:
                last = ctl.act(req["observation"]).tolist()
            except Exception:          # never leave the plant without a command: repeat the last voltages
                pass
            reply["action"] = last
        elif op == "reset":
            ctl.reset(req["action_low"], req["action_high"])
            last = [0.0] * len(req["action_low"])
            reply["ready"] = True
        elif op == "close":
            reply["closed"] = True
            out.write(dumps(reply) + "\n"); out.flush()
            return
        out.write(dumps(reply) + "\n"); out.flush()


if __name__ == "__main__":
    main()
