import numpy as np
import pandas as pd
import streamlit as st

from MakhloufMiniNN import (
    Tensor,
    Linear,
    ReLU,
    Sequential,
    MSELoss,
    CrossEntropyLoss,
    SGD,
)


st.set_page_config(
    page_title="Sara's Neural Network Studio",
    page_icon=":material/hub:",
    layout="wide",
)


def make_dataset(name):
    if name == "Linear":
        x_data = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]], dtype=np.float64)
        y_data = 2.0 * x_data + 1.0
    elif name == "XOR":
        x_data = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y_data = np.array([[0.0], [1.0], [1.0], [0.0]])
    else:
        x_data = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
        y_data = 3.0 * x_data + np.array([0.5, 0.5, 0.5, 0.5])
    return x_data, y_data


def graph_source(loss):
    nodes = []
    edges = []
    counter = {"value": 0}
    tensor_ids = {}

    def tensor_label(tensor):
        data = np.asarray(tensor.data)
        flat = data.reshape(-1)
        preview = ", ".join(f"{value:.2f}" for value in flat[:4])
        if flat.size > 4:
            preview += ", ..."
        return f"Tensor [{preview}]"

    def visit(tensor):
        if id(tensor) in tensor_ids:
            return
        tensor_id = f"T{counter['value']}"
        counter["value"] += 1
        tensor_ids[id(tensor)] = tensor_id
        nodes.append(
            f'{tensor_id}["{tensor_label(tensor)}"]'
        )
        creator = tensor.creator
        if creator is not None:
            function_id = f"F{counter['value']}"
            counter["value"] += 1
            function_name = creator.__class__.__name__
            nodes.append(
                f'{function_id}{{"{function_name}"}}'
            )
            edges.append(f"{function_id} --> {tensor_id}")
            for input_tensor in creator.inputs:
                visit(input_tensor)
                input_id = tensor_ids[id(input_tensor)]
                edges.append(f"{input_id} --> {function_id}")

    visit(loss)

    if not nodes:
        nodes.append('T0["Tensor"]')

    mermaid = "flowchart BT\n"
    mermaid += "\n".join(f"  {node}" for node in nodes)
    if edges:
        mermaid += "\n" + "\n".join(f"  {edge}" for edge in dict.fromkeys(edges))
    return mermaid


def gradient_table(model):
    rows = []
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        rows.append(
            {
                "Parameter": name,
                "Shape": str(parameter.shape),
                "Mean gradient": "" if grad is None else float(np.mean(np.asarray(grad))),
                "Max gradient": "" if grad is None else float(np.max(np.abs(np.asarray(grad)))),
            }
        )
    return pd.DataFrame(rows)


st.session_state.setdefault("loss_history", [])
st.session_state.setdefault("last_loss", None)

st.title("Sara's Neural Network Studio", icon=":material/hub:")
st.caption(
    "A hands-on NumPy lab for neural networks, automatic differentiation, and optimization."
)

overview_left, overview_right = st.columns([2, 1])
with overview_left:
    st.markdown(
        """
        This laboratory visualizes the forward pass, backward pass, parameter gradients,
        and a real training loop. The library stores every operation as a weakly linked
        `Function` creator inside a `Tensor`.
        """
    )
with overview_right:
    st.metric(
        "External numerical library",
        "NumPy",
        help="The implementation uses NumPy only for array and numerical operations.",
        border=True,
    )

with st.sidebar:
    st.header("Experiment settings", icon=":material/tune:")
    dataset_name = st.segmented_control(
        "Dataset",
        ["Linear", "Twice", "XOR"],
        default="Linear",
        key="dataset_name",
    )
    learning_rate = st.slider("Learning rate", 0.001, 1.0, 0.05, 0.001)
    epochs = st.slider("Epochs", 10, 500, 120, 10)
    momentum = st.slider("Momentum", 0.0, 0.95, 0.0, 0.05)
    run_training = st.button(
        "Run training",
        icon=":material/play_arrow:",
        type="primary",
        width="stretch",
    )

x_data, y_data = make_dataset(dataset_name)

tabs = st.tabs([
    "Training",
    "Forward and backward",
    "Mathematics",
    "Library test",
])

with tabs[0]:
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Dataset rows", len(x_data), border=True)
    metric_col2.metric("Input features", x_data.shape[1], border=True)
    metric_col3.metric("Output features", y_data.shape[1], border=True)

    if run_training:
        np.random.seed(42)
        model = Sequential(
            Linear(x_data.shape[1], 8),
            ReLU(),
            Linear(8, y_data.shape[1]),
        )
        optimizer = SGD(model.parameters(), lr=learning_rate, momentum=momentum)
        criterion = MSELoss()

        loss_history = []
        with st.status("Training the network...", expanded=False) as status:
            for epoch in range(epochs):
                optimizer.zero_grad()
                prediction = model(Tensor(x_data))
                loss = criterion(prediction, Tensor(y_data))
                loss.backward()
                optimizer.step()
                loss_history.append(float(loss.item()))
                if epoch == epochs - 1:
                    status.update(
                        label="Training complete",
                        state="complete",
                    )

        st.session_state.loss_history = loss_history
        st.session_state.last_loss = loss_history[-1]
        st.session_state.trained_model = model
        st.session_state.trained_prediction = prediction
        st.session_state.trained_loss = loss

    history = st.session_state.loss_history
    with st.container(border=True):
        st.subheader("Loss curve")
        if history:
            loss_frame = pd.DataFrame({
                "Epoch": np.arange(1, len(history) + 1),
                "Loss": history,
            })
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "decimal"},
                    "dataset": {"source": loss_frame},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "series": [{
                        "type": "line",
                        "encode": {"x": "Epoch", "y": "Loss"},
                        "showSymbol": False,
                        "smooth": True,
                    }],
                },
                alt="Training loss decreasing over epochs",
                height=360,
                key="loss_chart",
            )
            st.metric("Final loss", f"{history[-1]:.6f}", border=True)
        else:
            st.info("Choose the settings and run training to create a loss curve.")

    if "trained_model" in st.session_state:
        model = st.session_state.trained_model
        prediction = st.session_state.trained_prediction
        if y_data.shape[1] == 1:
            prediction_frame = pd.DataFrame({
                "Input": x_data[:, 0],
                "Prediction": np.asarray(prediction.data).reshape(-1),
                "Target": y_data[:, 0],
            })
            st.subheader("Predictions")
            st.dataframe(prediction_frame, hide_index=True, alt="Predicted and target values")

        st.subheader("Accumulated gradients")
        st.dataframe(
            gradient_table(model),
            hide_index=True,
            alt="Gradient values for every trainable parameter",
        )

with tabs[1]:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Forward pass")
        demo_model = Sequential(
            Linear(x_data.shape[1], 4),
            ReLU(),
            Linear(4, y_data.shape[1]),
        )
        demo_input = Tensor(x_data[:min(3, len(x_data))])
        demo_output = demo_model(demo_input)
        forward_frame = pd.DataFrame(
            np.asarray(demo_output.data),
            columns=[f"Output {i + 1}" for i in range(demo_output.shape[1])],
        )
        st.dataframe(
            forward_frame,
            hide_index=True,
            alt="Forward pass output values",
        )
        st.code(
            "h = ReLU(x @ W1 + b1)\ny = h @ W2 + b2",
            language="python",
        )

    with right:
        st.subheader("Computational graph")
        demo_loss = MSELoss()(demo_output, Tensor(y_data[:demo_output.shape[0]]))
        st.mermaid_chart(
            graph_source(demo_loss),
        )
        st.caption("Tensor nodes hold data and gradients. Function nodes hold backward rules.")

    st.subheader("Backward pass")
    demo_loss.backward()
    st.metric(
        "Example loss",
        f"{demo_loss.item():.6f}",
        border=True,
    )
    st.dataframe(
        gradient_table(demo_model),
        hide_index=True,
        alt="Example gradients after backward propagation",
    )

with tabs[2]:
    st.subheader("Core equations")
    math_col1, math_col2 = st.columns(2)
    with math_col1:
        st.markdown("**Linear layer**")
        st.latex(r"y = xW + b")
        st.markdown("**ReLU activation**")
        st.latex(r"\mathrm{ReLU}(x)=\max(0,x)")
        st.markdown("**Mean squared error**")
        st.latex(r"L=\frac{1}{N}\sum_i(y_i-\hat y_i)^2")
    with math_col2:
        st.markdown("**Chain rule**")
        st.latex(
            r"\frac{\partial L}{\partial W}"
            r"=\frac{\partial L}{\partial y}"
            r"\frac{\partial y}{\partial W}"
        )
        st.markdown("**Gradient descent**")
        st.latex(r"W \leftarrow W-\eta\nabla_WL")
        st.markdown("**Momentum SGD**")
        st.latex(r"v_t=\mu v_{t-1}+\nabla_WL")
        st.latex(r"W \leftarrow W-\eta v_t")

    with st.expander("Why shared parameter gradients accumulate", expanded=True):
        st.markdown(
            """
            In recurrent or repeated networks, the same `Parameter` can receive multiple
            gradients from different time steps. The engine adds every incoming gradient:

            `parameter.grad = parameter.grad + incoming_gradient`

            This prevents later time steps from replacing earlier derivatives.
            """
        )

with tabs[3]:
    st.subheader("Library verification")
    if st.button("Run smoke tests", icon=":material/science:", type="primary"):
        try:
            x = Tensor([2.0], requires_grad=True)
            y = x * x + Tensor([3.0])
            y.backward()
            assert np.allclose(y.data, [7.0])
            assert np.allclose(x.grad, [4.0])

            test_model = Sequential(
                Linear(3, 4),
                ReLU(),
                Linear(4, 2),
            )
            test_output = test_model(Tensor(np.ones((5, 3))))
            test_loss = CrossEntropyLoss()(
                test_output,
                Tensor([0, 1, 0, 1, 0]),
            )
            test_loss.backward()

            st.success("All smoke tests passed.")
            st.metric("Autograd result", "x² + 3 = 7", border=True)
            st.metric("Gradient dx/dy", "4.0", border=True)
            st.metric("Cross entropy loss", f"{test_loss.item():.6f}", border=True)
        except Exception as error:
            st.error(f"Smoke test failed: {error}")
