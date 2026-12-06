# Demo video: narration script (website only, about 2 min 50 s)

The file `Group2_Enterprise_Agent_demo.mp4` is a screen recording of the local web app (`python -m enterprise_agent.app`) with on-screen captions and no voice. To add narration, record it over the video with the lines below. The changed parts are highlighted in orange.

| Time | On screen | Narration |
|---|---|---|
| 0:00 | Workbench, default onboarding request | "This is our enterprise task agent running locally. We ask it to onboard new employee EMP-017 with a laptop and a desk." |
| 0:06 | Case report: status and interpretation | "The manager agent reads the request and finds the seven subtasks it needs across HR, Finance, Administration and IT." |
| 0:10 | Evidence decision | "HR retrieves only the records it may read, and Bayesian reasoning rates the joining record at 96.7 percent, so it is accepted." |
| 0:15 | Staff schedule | "The CSP gives every task a permitted, available employee and a time slot." |
| 0:20 | Action plan | "The STRIPS planner orders the work with uniform-cost search, ending in the final report." |
| 0:25 | IT execution | "At the protected IT step our Q-learning policy verifies the record, then executes." |
| 0:30 | Department handoffs, agent activity | "Department agents pass on only need-to-know facts, written by a small local language model. Each agent has its own reader role and tools." |
| 0:40 | Final report | "Everything is kept in a report and ledger for audit. Now we change one thing at a time." |
| 0:47 | Narrow request | "If the request only needs an IT account, the equipment and desk tasks are dropped: four subtasks, no approval." |
| 1:01 | `hello` | "An unclear request gets a clarification question, not a guess." |
| 1:07 | Outdated records | "When the official record is stale, confidence falls to 55 percent, so HR checks the HR system of record and reaches 97 percent." |
| 1:16 | Missing records | "With no usable records the agent stops and routes the case to a reviewer found by breadth-first search." |
| 1:25 | Approval pending, director rejects | "A pending approval becomes a condition in the schedule. The IT policy requests approval and waits; when the director rejects, it stops before issuing equipment." |
| 1:42 | Deadline change | "A tighter deadline arrives after planning: the CSP and planner re-solve and move the admin record from slot 3 to slot 1." |
| 1:55 | Workflow failure | "When the primary IT route fails, the planner replans from the current state onto the fallback route." |
| 2:06 | Restricted access | "An ordinary employee can't open this case, so it is refused before any record is read." |
| 2:13 | Account recovery, ticket 1955 | "For account recovery, IT uses a real EnterpriseBench ticket as evidence and schedules triage, recovery and closure." |
| 2:26 | Records & directory | "Search is filtered by role before ranking: an IT admin sees service tickets, and an employee doesn't." |
| 2:36 | Evaluation | "Finally, the evaluation tab shows the integrated outcomes, Q-learning against the rule baseline, and the training curve. Thank you." |

To re-record the video, run the web app and the script in your own screen recorder (for example OBS), following the same steps.
