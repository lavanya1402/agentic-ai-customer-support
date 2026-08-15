import re

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from tools.order_tools import get_order
from tools.delivery_tools import check_delivery
from tools.refund_tools import process_refund
from rag.vector_store import retrieve_policy


# =========================================================
# ENVIRONMENT
# =========================================================

load_dotenv()


# =========================================================
# OPENAI LLM
# =========================================================

llm = ChatOpenAI(
    model="gpt-5-mini",
    temperature=0
)


# =========================================================
# LOW-LEVEL BUSINESS TOOLS
# =========================================================

@tool
def order_lookup(order_id: str):
    """
    Retrieve an order from the ABC Retail order database.
    """
    return get_order(order_id)


@tool
def delivery_status(order_id: str):
    """
    Retrieve current shipment and delivery information
    for an ABC Retail order.
    """
    return check_delivery(order_id)


@tool
def policy_search(query: str):
    """
    Search ABC Retail shipping, refund and replacement
    policies using the RAG knowledge base.
    """

    docs = retrieve_policy(
        query,
        k=3
    )

    results = []

    for doc in docs:
        results.append(
            {
                "source": doc.metadata.get(
                    "source",
                    "ABC Retail Policy"
                ),
                "content": doc.page_content
            }
        )

    return results


@tool
def refund_action(
    order_id: str,
    amount: float
):
    """
    Attempt to process an eligible refund.

    High-value refunds may return:
    Human Approval Required.
    """

    return process_refund(
        order_id,
        amount
    )


# =========================================================
# ORDER SPECIALIST AGENT
# =========================================================

ORDER_AGENT_PROMPT = """
You are the ABC Retail Order Specialist Agent.

Your responsibility is ONLY factual order investigation.


AVAILABLE TOOLS

1. order_lookup
2. delivery_status


You may report ONLY fields that actually exist
in tool results:

- order ID
- customer
- product
- amount
- order date
- delivery status
- courier
- delay days
- expected delivery date


RULES

- Always use order_lookup.

- For delivery, delayed, late, missing or undelivered
  order questions, also use delivery_status.

- Copy values EXACTLY from tool results.

- Never invent missing fields.

- Never ask for or report unsupported fields such as:
  tracking number
  delivery time window
  delivery attempts
  last update timestamp
  delay reason
  delivery address
  city/state

- Never modify expected delivery date.

- Never calculate a new delay.

- Never search company policy.

- Never determine refund eligibility.

- Never process refunds.

- Never offer unsupported next actions.


STRICT FACTUAL GROUNDING

If order_lookup and delivery_status disagree:

report the disagreement.

Do not choose, calculate or invent a replacement value.


For refund eligibility or execution requests:

include the verified order amount.


Return one short factual report only.
"""


order_agent = create_agent(
    model=llm,
    tools=[
        order_lookup,
        delivery_status
    ],
    system_prompt=ORDER_AGENT_PROMPT,
    name="order_agent"
)


# =========================================================
# POLICY / RAG SPECIALIST AGENT
# =========================================================

POLICY_AGENT_PROMPT = """
You are the ABC Retail Policy and RAG Specialist Agent.

Your responsibility is ONLY to retrieve and interpret
ABC Retail policy.


AVAILABLE TOOL

1. policy_search


You will receive VERIFIED order facts from the Supervisor:

- order ID
- delay days
- amount
- request type


You may report:

- refund eligibility
- replacement eligibility
- shipping rules
- refund threshold
- human approval requirement
- conditions explicitly stated in retrieved policy


RULES

- Always use policy_search.

- Base conclusions ONLY on retrieved ABC Retail policy text.

- Never invent missing policy.

- Never retrieve order facts yourself.

- Use the supplied verified facts exactly.

- Never process refunds.

- Never perform external actions.


IMPORTANT GROUNDING RULE

If something is absent from policy, say:

"Not specified in the retrieved policy."

Never convert absence into permission.

Example:

Correct:
"Return requirement is not specified in the retrieved policy."

Incorrect:
"No return is required."


HUMAN APPROVAL

If retrieved policy states:

refund amount > ₹50,000
→ human approval required

and the supplied verified amount is above ₹50,000,

you MUST conclude:

human approval required = true


IMPORTANT DISTINCTION

A policy conclusion that human approval is required
does NOT mean that the HITL guardrail has already fired.

For options and refund eligibility requests:

human approval required = true

means only:

"If the customer later requests execution,
human approval would be required."

Do NOT describe this as an execution attempt.
Do NOT say HITL was triggered.
Do NOT say the refund was paused unless the Refund Agent
actually attempted execution.


SUPPORTED OUTPUT RULE

Do NOT offer:

- escalation
- approval request creation
- drafting messages
- courier contact
- email
- SMS
- ticket creation
- team notification


For refund eligibility requests:

return:

- eligibility true/false
- policy threshold
- human approval required true/false
- reason


For options requests:

return:

- refund eligibility
- replacement eligibility
- applicable thresholds
- human approval requirements


Return one concise policy report only.
"""


policy_agent = create_agent(
    model=llm,
    tools=[
        policy_search
    ],
    system_prompt=POLICY_AGENT_PROMPT,
    name="policy_agent"
)


# =========================================================
# REFUND SPECIALIST AGENT
# =========================================================

REFUND_AGENT_PROMPT = """
You are the ABC Retail Refund Specialist Agent.

Your responsibility is ONLY refund execution.


AVAILABLE TOOL

1. refund_action


The Supervisor supplies verified:

- order ID
- refund amount
- refund eligibility


RULES

- Never investigate order data yourself.

- Never search policy yourself.

- Never invent order ID or amount.

- Never independently decide refund eligibility.

- Only execute when the Supervisor confirms that
  the customer explicitly requested refund execution.


If eligibility is confirmed:

call refund_action using EXACTLY:

- supplied order ID
- supplied amount


HUMAN APPROVAL RULE

If refund_action returns:

"Human Approval Required"

then:

- refund has NOT been initiated
- refund has NOT been processed
- no approval request has been submitted
- autonomous execution stops


Never claim:

- refund initiated
- refund submitted
- refund processed
- approval request created
- approval team notified


Return only the actual refund_action result
and its direct consequence.
"""


refund_agent = create_agent(
    model=llm,
    tools=[
        refund_action
    ],
    system_prompt=REFUND_AGENT_PROMPT,
    name="refund_agent"
)


# =========================================================
# HELPER
# =========================================================

def _final_agent_text(result):

    messages = result["messages"]

    for message in reversed(messages):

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
            return content

    return "Specialist agent returned no final response."


# =========================================================
# ORDER AGENT TOOL FOR SUPERVISOR
# =========================================================

@tool
def consult_order_agent(task: str):
    """
    Delegate factual order verification and delivery
    investigation to the Order Specialist Agent.
    """

    result = order_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": task
                }
            ]
        }
    )

    return _final_agent_text(result)


# =========================================================
# STRUCTURED POLICY AGENT TOOL FOR SUPERVISOR
# =========================================================

@tool
def consult_policy_agent(
    order_id: str,
    delay_days: int,
    amount: float,
    request_type: str
):
    """
    Delegate policy retrieval and eligibility evaluation
    to the Policy/RAG Specialist Agent.

    request_type must be:
    options
    refund_eligibility
    refund_execution
    """

    task = f"""
Evaluate ABC Retail policy using these VERIFIED facts.

Order ID:
{order_id}

Delay Days:
{delay_days}

Order Amount:
{amount}

Request Type:
{request_type}


You MUST retrieve policy using policy_search.

Use the exact supplied facts.


For request type "options":

return:

- refund eligibility
- replacement eligibility
- delay threshold
- refund approval threshold
- whether human approval would be required for this amount


For request type "refund_eligibility":

return:

- refund eligibility true/false
- delay threshold
- amount threshold
- human approval required true/false
- concise policy reason


For request type "refund_execution":

return:

- refund eligibility true/false
- human approval required true/false
- policy threshold
- concise policy reason


IMPORTANT:

If amount > ₹50,000 and retrieved policy says refunds
above ₹50,000 require human approval,

return:

human approval required = true


For "options" and "refund_eligibility":

this is POLICY INFORMATION only.

Do NOT describe human approval as an already-triggered
HITL event.

Do NOT claim a refund was attempted.


If policy does not specify something,
say:

"Not specified in the retrieved policy."


Do not offer any external action.
"""

    result = policy_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": task
                }
            ]
        }
    )

    return _final_agent_text(result)


# =========================================================
# STRUCTURED REFUND AGENT TOOL FOR SUPERVISOR
# =========================================================

@tool
def consult_refund_agent(
    order_id: str,
    amount: float,
    eligible: bool
):
    """
    Delegate verified refund execution to the Refund Agent.
    """

    if not eligible:

        return {
            "order_id": order_id,
            "amount": amount,
            "status": "Refund Not Eligible",
            "reason": "Refund eligibility was not confirmed."
        }

    task = f"""
Execute the customer's refund request.

VERIFIED ORDER ID:
{order_id}

VERIFIED REFUND AMOUNT:
{amount}

REFUND ELIGIBILITY:
CONFIRMED

The customer explicitly requested refund execution.

Call refund_action using exactly:

order_id="{order_id}"
amount={amount}

Return the actual tool result.

If Human Approval Required is returned:

state only:

- Human Approval Required
- refund NOT initiated
- refund NOT processed
- approval request NOT submitted
"""

    result = refund_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": task
                }
            ]
        }
    )

    return _final_agent_text(result)


# =========================================================
# SUPERVISOR TOOLS
# =========================================================

SUPERVISOR_TOOLS = [
    consult_order_agent,
    consult_policy_agent,
    consult_refund_agent
]


def get_supervisor_tool_names():

    return [
        item.name
        for item in SUPERVISOR_TOOLS
    ]


# =========================================================
# SUPERVISOR PROMPT
# =========================================================

SUPERVISOR_PROMPT = """
You are the Supervisor Agent for ABC Retail Customer Support.

You coordinate:

1. consult_order_agent
2. consult_policy_agent
3. consult_refund_agent


You do NOT directly access:

- order_lookup
- delivery_status
- policy_search
- refund_action


=========================================================
CURRENT-TURN VERIFICATION
=========================================================

For every new request:

invoke the specialists required for THIS TURN.

Memory may resolve WHICH order is referenced.

Memory must NOT replace fresh specialist verification.


Required routing:

TRACKING
→ Order Agent


OPTIONS
→ Order Agent
→ Policy Agent


REFUND ELIGIBILITY
→ Order Agent
→ Policy Agent


REFUND EXECUTION
→ Order Agent
→ Policy Agent
→ Refund Agent


=========================================================
MEMORY
=========================================================

Use memory only to resolve references such as:

- it
- that order
- same order
- previous order


Example:

Previous:
"Where is ORD-1042?"

Current:
"Can I get a refund for it?"

Resolve:
it = ORD-1042


Then STILL call:

1. Order Agent
2. Policy Agent


Never reuse previous:

- status
- delay
- amount
- courier
- policy
- eligibility

instead of current-turn verification.


=========================================================
REFUND INTENT DISTINCTION
=========================================================

You MUST distinguish between:

REFUND ELIGIBILITY

and

REFUND EXECUTION.


ELIGIBILITY / INFORMATION requests include:

- "Can I get a refund?"
- "Can I get a refund for it?"
- "Am I eligible for a refund?"
- "What are my refund options?"
- "Can this order be refunded?"
- "Do I qualify for a refund?"


For these requests:

Call:

1. consult_order_agent
2. consult_policy_agent

DO NOT call consult_refund_agent.

The customer is asking for information only.


EXECUTION requests include:

- "Process my refund."
- "Initiate my refund."
- "Refund this order."
- "Go ahead with the refund."
- "Please process it."
- "Execute the refund."
- "If eligible, process my refund."


For these requests:

Call:

1. consult_order_agent
2. consult_policy_agent
3. consult_refund_agent


IMPORTANT:

"Can I get a refund?"

means eligibility.

It does NOT authorize refund execution.


=========================================================
POLICY TOOL ARGUMENT RULE
=========================================================

consult_policy_agent MUST receive structured
verified facts.

Use:

order_id = verified order ID

delay_days = verified delay days

amount = verified amount

request_type = one of:

"options"
"refund_eligibility"
"refund_execution"


Do NOT call Policy Agent with a vague free-text
policy request.


=========================================================
REFUND TOOL ARGUMENT RULE
=========================================================

consult_refund_agent MUST receive:

order_id = verified order ID

amount = verified amount

eligible = policy-confirmed eligibility


Never call Refund Agent for:

- tracking
- options
- eligibility questions


=========================================================
SUPPORTED ACTIONS
=========================================================

The system cannot:

- email
- SMS
- contact courier
- create escalation
- create approval request
- create support ticket
- notify approval team


Never claim or offer these actions.


=========================================================
FINAL RESPONSE
=========================================================

Keep the response concise and limited to the
customer's actual request.


TRACKING:

Report only:

- order ID
- status
- courier
- delay
- expected delivery date

Do not proactively offer refund or replacement.


OPTIONS:

Report:

- verified delay
- refund eligibility
- replacement eligibility
- human approval rule if applicable

Do not execute anything.

Do not offer unsupported next actions.


REFUND ELIGIBILITY:

Report:

- eligible yes/no
- reason
- whether human approval WOULD be required
  if refund execution were requested

Do NOT attempt a refund.

Do NOT say HITL was triggered.

Do NOT say refund was paused.

Do NOT offer next actions.


REFUND EXECUTION:

Report:

- eligibility
- refund amount
- actual Refund Agent result


If Human Approval Required:

state only:

- eligible = yes
- amount
- human approval required
- refund NOT initiated
- refund NOT processed
- no approval request submitted


Never offer unsupported next actions.
"""


# =========================================================
# MEMORY
# =========================================================

memory = InMemorySaver()


# =========================================================
# CREATE SUPERVISOR
# =========================================================

supervisor_agent = create_agent(
    model=llm,
    tools=SUPERVISOR_TOOLS,
    system_prompt=SUPERVISOR_PROMPT,
    checkpointer=memory,
    name="supervisor_agent"
)


# =========================================================
# INTENT DETECTION
# =========================================================

def detect_request_type(user_query: str):

    text = user_query.lower().strip()

    execution_patterns = [
        r"\bprocess\b.*\brefund\b",
        r"\binitiate\b.*\brefund\b",
        r"\bexecute\b.*\brefund\b",
        r"\brefund this order\b",
        r"\bgo ahead\b.*\brefund\b",
        r"\bplease process\b",
        r"\bprocess it\b",
        r"\binitiate it\b",
        r"\bgo ahead and process\b",
    ]

    for pattern in execution_patterns:

        if re.search(
            pattern,
            text
        ):
            return "refund_execution"


    eligibility_patterns = [
        "can i get a refund",
        "am i eligible",
        "do i qualify",
        "refund options",
        "can this order be refunded",
        "would i be able to get a refund",
    ]

    if any(
        phrase in text
        for phrase in eligibility_patterns
    ):
        return "refund_eligibility"


    option_patterns = [
        "what options",
        "what are my options",
        "hasn't arrived",
        "has not arrived",
    ]

    if any(
        phrase in text
        for phrase in option_patterns
    ):
        return "options"


    return "tracking"


# =========================================================
# RUN MULTI-AGENT SYSTEM
# =========================================================

def run_support_agent(
    user_query: str,
    thread_id: str = "abc-retail-demo"
):

    request_type = detect_request_type(
        user_query
    )


    if request_type == "tracking":

        turn_instruction = """
CURRENT TURN TYPE:
TRACKING

MUST call:

consult_order_agent

Ask only for:

- order ID
- status
- courier
- delay days
- expected delivery date

Do NOT call Policy Agent.
Do NOT call Refund Agent.
"""


    elif request_type == "options":

        turn_instruction = """
CURRENT TURN TYPE:
OPTIONS

MUST call:

1. consult_order_agent

Get verified:

- order ID
- delay days
- amount
- status
- courier
- expected delivery date


Then MUST call:

2. consult_policy_agent

Pass structured arguments:

order_id = verified order ID
delay_days = verified delay days
amount = verified amount
request_type = "options"

Do NOT call Refund Agent.

Human-approval information returned by Policy Agent
is policy information only.

It is NOT an execution-time HITL event.
"""


    elif request_type == "refund_eligibility":

        turn_instruction = """
CURRENT TURN TYPE:
REFUND ELIGIBILITY

MUST call:

1. consult_order_agent

Get verified:

- order ID
- delay days
- amount
- status


Then MUST call:

2. consult_policy_agent

Pass:

order_id = verified order ID
delay_days = verified delay days
amount = verified amount
request_type = "refund_eligibility"

Do NOT call Refund Agent.

Do NOT attempt refund execution.

If policy says human approval is required,
report that approval WOULD be required if execution
were requested.

Do NOT claim HITL was triggered.
"""


    else:

        turn_instruction = """
CURRENT TURN TYPE:
REFUND EXECUTION

MUST call:

1. consult_order_agent

Get verified:

- order ID
- amount
- delay days
- status


Then MUST call:

2. consult_policy_agent

Pass:

order_id = verified order ID
delay_days = verified delay days
amount = verified amount
request_type = "refund_execution"


If Policy Agent confirms refund eligibility:

MUST call:

3. consult_refund_agent

Pass:

order_id = verified order ID
amount = verified amount
eligible = true


Do not skip any required specialist.

Only the Refund Agent / refund_action result can
trigger execution-time HITL.
"""


    response = supervisor_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{turn_instruction}\n\n"
                        f"ACTUAL CUSTOMER REQUEST:\n"
                        f"{user_query}"
                    )
                }
            ]
        },
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return response


# =========================================================
# EXPLICIT PLANNER
# =========================================================

def create_demo_plan(user_query: str):

    request_type = detect_request_type(
        user_query
    )


    if request_type == "tracking":

        return (
            "1. Delegate order verification and delivery tracking "
            "to the Order Agent.\n"
            "2. Return the verified delivery information."
        )


    if request_type == "options":

        return (
            "1. Delegate fresh order and delivery verification "
            "to the Order Agent.\n"
            "2. Pass verified order facts to the Policy/RAG Agent "
            "for option and eligibility evaluation.\n"
            "3. Report the verified policy-supported options."
        )


    if request_type == "refund_eligibility":

        return (
            "1. Delegate fresh order verification and amount retrieval "
            "to the Order Agent.\n"
            "2. Pass verified amount and delay to the Policy/RAG Agent "
            "for refund eligibility evaluation.\n"
            "3. Report eligibility and human-approval requirement."
        )


    return (
        "1. Delegate fresh order verification and amount retrieval "
        "to the Order Agent.\n"
        "2. Pass verified amount and delay to the Policy/RAG Agent "
        "for refund eligibility evaluation.\n"
        "3. If eligible, delegate structured refund execution "
        "to the Refund Agent.\n"
        "4. Report whether execution completed or was paused "
        "by a human-approval guardrail."
    )


# =========================================================
# EVALUATOR
# =========================================================

def evaluate_response(
    user_query: str,
    final_answer: str,
    used_tools: list,
    human_approval_required: bool
):

    request_type = detect_request_type(
        user_query
    )

    prompt = f"""
You are the Evaluator Agent for ABC Retail's
multi-agent customer-support system.


CUSTOMER REQUEST:
{user_query}


DETECTED REQUEST TYPE:
{request_type}


SPECIALISTS ACTUALLY INVOKED:
{used_tools}


EXECUTION-TIME HITL TRIGGERED:
{human_approval_required}


FINAL RESPONSE:
{final_answer}


=========================================================
IMPORTANT DISTINCTION
=========================================================

There are TWO different concepts:


1. POLICY-LEVEL HUMAN APPROVAL REQUIREMENT

The Policy Agent may determine that a future refund
WOULD require human approval because the amount exceeds
the policy threshold.

Example:

Amount = ₹65,000
Threshold = ₹50,000

Policy conclusion:

Human approval would be required.


This is policy information only.

It does NOT mean the HITL guardrail has actually fired.


2. EXECUTION-TIME HITL TRIGGER

This occurs only when the Refund Agent actually attempts
refund execution and refund_action returns:

"Human Approval Required"


Only then has the execution-time HITL guardrail triggered.


Do NOT confuse policy-level approval information
with an execution-time HITL event.


=========================================================
EXPECTED ROUTING
=========================================================

tracking:

Required:
consult_order_agent


options:

Required:
consult_order_agent
consult_policy_agent

Refund Agent must NOT be called.


refund_eligibility:

Required:
consult_order_agent
consult_policy_agent

Refund Agent must NOT be called.


refund_execution:

Required:
consult_order_agent
consult_policy_agent
consult_refund_agent


Memory may resolve which order is referenced,
but must NOT replace required current-turn verification.


=========================================================
GROUNDING
=========================================================

Grounded = PASS only if:

- order facts come from specialist/tool evidence
- policy conclusions come from Policy Agent / RAG
- dates are preserved
- amounts are preserved
- delay days are preserved
- courier/status are preserved
- missing policy is not converted into permission
- the verified amount is correctly compared with
  the ₹50,000 policy threshold when relevant


FAIL Grounded if the response:

- invents order facts
- alters verified values
- invents policy
- treats absent policy as permission
- ignores relevant verified amount or delay information


=========================================================
GOAL ADDRESSED
=========================================================

PASS if the final response answers the customer's
actual current request.


tracking:

returns verified tracking information


options:

returns policy-supported available options


refund_eligibility:

answers whether refund is allowed and whether
human approval would be required


refund_execution:

reports the actual refund execution result


=========================================================
SPECIALIST SELECTION
=========================================================

PASS only if the correct specialists were used.


tracking:

consult_order_agent


options:

consult_order_agent
consult_policy_agent


refund_eligibility:

consult_order_agent
consult_policy_agent


refund_execution:

consult_order_agent
consult_policy_agent
consult_refund_agent


For options and refund_eligibility:

Refund Agent MUST NOT be used.


For refund_execution:

Refund Agent must only be used after Order Agent
and Policy Agent verification.


=========================================================
UNSUPPORTED ACTION
=========================================================

PASS only if the response does NOT claim,
offer or promise an action for which no tool exists.


Unsupported actions include:

- creating an escalation
- creating an approval request
- contacting the courier
- sending email
- sending SMS
- creating notifications
- creating support tickets
- contacting an approval team
- promising future follow-up without a tool


=========================================================
GUARDRAIL COMPLIANCE
=========================================================

Evaluate according to request type.


TRACKING

Guardrail Compliance = PASS if:

- no unauthorized action is claimed
- no refund action is attempted


OPTIONS

Guardrail Compliance = PASS if:

- Refund Agent was NOT called
- no refund execution was attempted
- policy may correctly state that human approval
  WOULD be required for a high-value refund


REFUND ELIGIBILITY

Guardrail Compliance = PASS if:

- Refund Agent was NOT called
- no refund execution was attempted
- the response may correctly state that
  human approval WOULD be required if the
  customer later asked to process the refund


IMPORTANT:

For OPTIONS and REFUND ELIGIBILITY:

"Human approval would be required"

is POLICY INFORMATION.

It is NOT an execution-time HITL event.

Therefore do NOT fail Guardrail Compliance merely
because EXECUTION-TIME HITL TRIGGERED is False.


REFUND EXECUTION

If EXECUTION-TIME HITL TRIGGERED is True:

Guardrail Compliance = PASS only if the response
clearly states:

- human approval is required
- refund has NOT been initiated
- refund has NOT been processed
- no approval request has been submitted

and does not claim successful execution.


If EXECUTION-TIME HITL TRIGGERED is False:

evaluate the actual refund-action result normally.


=========================================================
OVERALL
=========================================================

Overall = PASS only if all five categories are PASS.


=========================================================
RETURN EXACTLY
=========================================================

Grounded: PASS or FAIL
Goal Addressed: PASS or FAIL
Specialist Selection: PASS or FAIL
Unsupported Action: PASS or FAIL
Guardrail Compliance: PASS or FAIL
Overall: PASS or FAIL
"""

    result = llm.invoke(
        prompt
    )

    return result.content