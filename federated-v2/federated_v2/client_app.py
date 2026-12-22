"""ClientApp of the protocol v2 Flower app: unpack, call ``client_logic``, pack."""
from __future__ import annotations

from flwr.app import Context, Message
from flwr.clientapp import ClientApp

from federated_v2.client_logic import ClientRuntime, handle_fit, handle_score
from federated_v2.wire import discover_reply, is_discovery

app = ClientApp()
_RUNTIME = ClientRuntime()


def _user(context: Context) -> int:
    """One client is one user: the partition id is the user index."""
    return int(context.node_config["partition-id"])


@app.train()
def train(msg: Message, context: Context) -> Message:
    """One training participation of this client."""
    return Message(content=handle_fit(msg.content, _user(context), _RUNTIME), reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Score this client's candidate list, or answer a discovery request with its user index."""
    if is_discovery(msg.content):
        return Message(content=discover_reply(_user(context)), reply_to=msg)
    return Message(content=handle_score(msg.content, _user(context), _RUNTIME), reply_to=msg)
