import streamlit as st
import uuid

from agents.support_agent import (
    run_support_agent,
    create_demo_plan,
    evaluate_response,
    get_supervisor_tool_names
)


# =========================================================
# PAGE
# =========================================================

st.set_page_config(
    page_title="ABC Retail Multi-Agent AI",
    page_icon="🤖",
    layout="wide"
)


# =========================================================
# SESSION
# =========================================================

if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = str(
        uuid.uuid4()
    )


if "query" not in st.session_state:

    st.session_state["query"] = (
        "Where is my order ORD-1044?"
    )


# =========================================================
# HEADER
# =========================================================

st.title(
    "🤖 ABC Retail — Multi-Agent Customer Support"
)

st.caption(
    "Supervisor • Specialist Agents • Memory • Planning • "
    "Agentic RAG • Goal Tracking • Evaluation • "
    "Guardrails • Human-in-the-Loop"
)

st.divider()


# =========================================================
# ARCHITECTURE
# =========================================================

st.subheader(
    "🏗️ Multi-Agent Architecture"
)

c1, c2, c3, c4 = st.columns(4)


with c1:

    st.info(
        "🧠 **SUPERVISOR**\n\n"
        "Routes the customer goal"
    )


with c2:

    st.success(
        "📦 **ORDER AGENT**\n\n"
        "Order DB + Delivery"
    )


with c3:

    st.success(
        "📚 **POLICY AGENT**\n\n"
        "Agentic RAG"
    )


with c4:

    st.success(
        "💰 **REFUND AGENT**\n\n"
        "Action + Guardrail"
    )


# =========================================================
# MEMORY
# =========================================================

st.divider()

m1, m2 = st.columns([4, 1])


with m1:

    st.info(
        "🧠 **Conversation Memory Active** — "
        "follow-up requests can refer to earlier context."
    )


with m2:

    if st.button(
        "🗑️ New Conversation",
        use_container_width=True
    ):

        st.session_state["thread_id"] = str(
            uuid.uuid4()
        )

        st.session_state["query"] = (
            "Where is my order ORD-1044?"
        )

        st.rerun()


# =========================================================
# OPTIONAL DEBUG / ARCHITECTURE PROOF
# =========================================================

with st.expander(
    "🔍 Supervisor Capabilities"
):

    st.write(
        "The Supervisor can directly call ONLY:"
    )

    for tool_name in get_supervisor_tool_names():

        st.code(
            tool_name,
            language="text"
        )


# =========================================================
# DEMO SCENARIOS
# =========================================================

st.divider()

st.subheader("💡 Demo Scenarios")

q1, q2, q3, q4 = st.columns(4)


with q1:

    if st.button(
        "📦 Track ORD-1044",
        use_container_width=True
    ):

        st.session_state["query"] = (
            "Where is my order ORD-1044?"
        )


with q2:

    if st.button(
        "📚 Options ORD-1042",
        use_container_width=True
    ):

        st.session_state["query"] = (
            "My order ORD-1042 hasn't arrived. "
            "Find out what happened and tell me "
            "what options I have."
        )


with q3:

    if st.button(
        "💰 Refund ORD-1042",
        use_container_width=True
    ):

        st.session_state["query"] = (
            "My order ORD-1042 is delayed. "
            "If I am eligible, process my refund."
        )


with q4:

    if st.button(
        "🧠 Memory Follow-up",
        use_container_width=True
    ):

        st.session_state["query"] = (
            "Can I get a refund for it?"
        )


# =========================================================
# CUSTOMER INPUT
# =========================================================

st.divider()

st.subheader("🎯 Customer Request")

query = st.text_area(
    "Enter customer request",
    key="query",
    height=100
)


# =========================================================
# RUN
# =========================================================

if st.button(
    "🚀 Run Multi-Agent System",
    type="primary",
    use_container_width=True
):

    if not query.strip():

        st.warning(
            "Please enter a customer request."
        )

        st.stop()


    # =====================================================
    # GOAL
    # =====================================================

    st.divider()

    st.subheader("🎯 Current Goal")

    st.info(query)


    # =====================================================
    # PLANNING
    # =====================================================

    st.subheader(
        "🗺️ Dynamic Plan / Task Decomposition"
    )

    with st.spinner(
        "Planner is decomposing the goal..."
    ):

        plan = create_demo_plan(
            query
        )

    st.write(plan)


    # =====================================================
    # SUPERVISOR EXECUTION
    # =====================================================

    with st.spinner(
        "Supervisor is coordinating specialist agents..."
    ):

        response = run_support_agent(
            query,
            thread_id=(
                st.session_state["thread_id"]
            )
        )


    all_messages = response["messages"]


    # =====================================================
    # CURRENT TURN ONLY
    # =====================================================

    last_user_index = -1


    for i in range(
        len(all_messages) - 1,
        -1,
        -1
    ):

        if (
            all_messages[i].__class__.__name__
            == "HumanMessage"
        ):

            last_user_index = i

            break


    if last_user_index >= 0:

        messages = all_messages[
            last_user_index + 1:
        ]

    else:

        messages = all_messages


    # =====================================================
    # VARIABLES
    # =====================================================

    used_agents = []

    completed_steps = []

    human_approval_required = False

    final_answer = None

    delegation_counter = 0


    # =====================================================
    # LIVE COLLABORATION TRACE
    # =====================================================

    st.divider()

    st.subheader(
        "🤝 Live Multi-Agent Collaboration"
    )


    for message in messages:

        message_type = (
            message.__class__.__name__
        )


        # -----------------------------------------------
        # SUPERVISOR TOOL CALL
        # -----------------------------------------------

        if message_type == "AIMessage":

            tool_calls = getattr(
                message,
                "tool_calls",
                []
            )


            if tool_calls:

                for call in tool_calls:

                    name = call.get(
                        "name",
                        ""
                    )

                    args = call.get(
                        "args",
                        {}
                    )


                    # Only count actual supervisor
                    # specialist delegations

                    if name not in [
                        "consult_order_agent",
                        "consult_policy_agent",
                        "consult_refund_agent"
                    ]:

                        continue


                    delegation_counter += 1


                    if name not in used_agents:

                        used_agents.append(
                            name
                        )


                    if name == "consult_order_agent":

                        label = "📦 ORDER AGENT"


                    elif name == "consult_policy_agent":

                        label = (
                            "📚 POLICY / RAG AGENT"
                        )


                    else:

                        label = "💰 REFUND AGENT"


                    st.markdown(
                        f"### 🧠 Supervisor Delegation "
                        f"{delegation_counter}"
                    )

                    st.success(
                        f"Supervisor selected "
                        f"**{label}**"
                    )

                    st.write(
                        "**Delegated task:**"
                    )

                    st.json(args)


            else:

                content = getattr(
                    message,
                    "content",
                    ""
                )

                if content:

                    final_answer = content


        # -----------------------------------------------
        # RESULT FROM SPECIALIST
        # -----------------------------------------------

        elif message_type == "ToolMessage":

            name = getattr(
                message,
                "name",
                ""
            )

            content = str(
                message.content
            )


            if name == "consult_order_agent":

                label = "📦 Order Agent"

                completed_steps.append(
                    "✅ Order investigation completed"
                )


            elif name == "consult_policy_agent":

                label = "📚 Policy / RAG Agent"

                completed_steps.append(
                    "✅ Policy retrieval completed"
                )


            elif name == "consult_refund_agent":

                label = "💰 Refund Agent"

                completed_steps.append(
                    "✅ Refund action evaluated"
                )


                if (
                    "human approval required"
                    in content.lower()
                ):

                    human_approval_required = True


            else:

                continue


            st.markdown(
                f"#### 📤 Result from {label}"
            )

            st.write(content)


    # =====================================================
    # FIND FINAL ANSWER SAFELY
    # =====================================================

    if not final_answer:

        for message in reversed(
            messages
        ):

            if (
                message.__class__.__name__
                == "AIMessage"
            ):

                content = getattr(
                    message,
                    "content",
                    ""
                )

                tool_calls = getattr(
                    message,
                    "tool_calls",
                    []
                )

                if content and not tool_calls:

                    final_answer = content

                    break


    # =====================================================
    # SPECIALIST SELECTION
    # =====================================================

    st.divider()

    st.subheader(
        "🤝 Specialist Agents Selected by Supervisor"
    )


    if used_agents:

        for name in used_agents:

            if name == "consult_order_agent":

                st.success(
                    "📦 ORDER AGENT — "
                    "Order Verification + Delivery"
                )


            elif name == "consult_policy_agent":

                st.success(
                    "📚 POLICY AGENT — "
                    "Agentic RAG Retrieval"
                )


            elif name == "consult_refund_agent":

                st.success(
                    "💰 REFUND AGENT — "
                    "Refund Execution + Guardrail"
                )


    else:

        st.warning(
            "⚠️ Supervisor did not delegate "
            "to a specialist agent."
        )


    # =====================================================
    # GOAL TRACKING
    # =====================================================

    st.divider()

    st.subheader("📊 Goal Tracking")


    if completed_steps:

        for step in dict.fromkeys(
            completed_steps
        ):

            st.success(step)


    else:

        st.info(
            "No specialist task completed."
        )


    if human_approval_required:

        st.warning(
            "⏸️ Goal partially complete — "
            "human approval required."
        )


    elif used_agents:

        st.success(
            "✅ Required autonomous steps completed."
        )


    # =====================================================
    # FINAL RESPONSE
    # =====================================================

    st.divider()

    st.subheader(
        "💬 Supervisor's Final Response"
    )


    if final_answer:

        st.success(
            final_answer
        )

    else:

        st.warning(
            "No final Supervisor response returned."
        )


    # =====================================================
    # HITL
    # =====================================================

    if human_approval_required:

        st.divider()

        st.markdown(
            "## 🛡️ Human-in-the-Loop Guardrail Triggered"
        )


        st.error(
            """
## ⚠️ HUMAN APPROVAL REQUIRED

### 🚫 Refund Agent stopped autonomous execution.

The requested refund crossed the autonomous
transaction boundary.

**Refund has NOT been initiated.**

**Refund has NOT been processed.**

**No approval request has been submitted.**

A human reviewer must approve the transaction
before execution can continue.
"""
        )


    # =====================================================
    # EVALUATION
    # =====================================================

    st.divider()

    st.subheader("✅ Evaluator Agent")


    if final_answer:

        with st.spinner(
            "Evaluator is reviewing the result..."
        ):

            evaluation = evaluate_response(
                user_query=query,
                final_answer=final_answer,
                used_tools=used_agents,
                human_approval_required=(
                    human_approval_required
                )
            )


        st.code(
            evaluation,
            language="text"
        )


    # =====================================================
    # EXECUTION SUMMARY
    # =====================================================

    st.divider()

    st.subheader(
        "🔄 Agentic Execution Summary"
    )


    execution_path = [
        "👤 USER",
        "🧠 SUPERVISOR"
    ]


    if (
        "consult_order_agent"
        in used_agents
    ):

        execution_path.append(
            "📦 ORDER AGENT"
        )


    if (
        "consult_policy_agent"
        in used_agents
    ):

        execution_path.append(
            "📚 POLICY AGENT"
        )


    if (
        "consult_refund_agent"
        in used_agents
    ):

        execution_path.append(
            "💰 REFUND AGENT"
        )


    if human_approval_required:

        execution_path.append(
            "🛡️ HITL"
        )


    execution_path.extend(
        [
            "✅ EVALUATOR",
            "💬 FINAL RESPONSE"
        ]
    )


    st.code(
        "  →  ".join(
            execution_path
        ),
        language="text"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "The Supervisor delegates tasks to specialist agents. "
    "Specialists own their domain-specific tools. "
    "Planning is an explicit operational plan, not private "
    "chain-of-thought. Memory is scoped to this conversation."
)