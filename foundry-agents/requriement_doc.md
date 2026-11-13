Industrial Clara PoC with MS Local Foundry

Executive Summary
Agratas is building a next-generation gigafactory designed to operate as an intelligent, software-defined manufacturing environment. To support this vision, we propose piloting AstraWorks — an AI-powered Workforce Companion that unifies safety, training, access control, and operational guidance into a single voice-first experience accessible via shared industrial devices and PPE-integrated wearables.
This concept note proposes a focused Proof of Concept (PoC) with Microsoft Foundry to validate whether a hybrid edge-cloud AI architecture can reliably support safety-critical, multilingual workforce interactions in a factory setting.
The PoC is intentionally narrow in scope to evaluate platform viability, deployment feasibility, and operational impact before committing to scaled implementation.
Strategic Intent
The AstraWorks platform aligns directly with Agratas’ ambition to build an AI-native gigafactory where workforce intelligence is embedded into daily operations.
The PoC aims to answer a foundational question:
Can an AI companion safely guide worker decisions in real time while operating within the latency, reliability, and determinism requirements of battery manufacturing?
If validated, AstraWorks becomes a cornerstone capability enabling:
•	Safer shop-floor navigation
•	Reduced supervisory dependency
•	Faster worker onboarding
•	Standardized operational knowledge / SOP/Technical Documentation Knowledge
•	Increased compliance with zone protocols
Persona[PS1.1]
1.	Line/Machine Operator
a.	Primary Role: Run day‑to‑day electrode processes
b.	Typical Areas: Mixing, Coating, Drying, Calendaring, Slitting
Key Responsibilities
•	Operate mixers, coaters, dryers, calendaring and slitting machines
•	Load materials (active material, binder, solvent, foil)
•	Monitor HMI parameters (speed, temperature, viscosity, thickness)
•	Respond to alarms and basic deviations
•	Perform in‑process checks (visual, thickness, weight)

Digital Touchpoints
•	PLC / HMI screens
•	MES work instructions
•	SPC dashboards
•	Alarm systems

2.	Shift Supervisor / Line Supervisor
a.	Primary Role: Shift level production control
Key Responsibilities
•	Ensure production targets (throughput, yield, uptime)
•	Manage shift manpower
•	Handle minor quality or process issues
•	Approve line changeovers and restarts
•	Escalate deviations
Digital Touchpoints
•	MES dashboards (OEE, downtime)
•	Shift handover reports
•	Andon escalation tools

3.	Production Manager (Electrode Area)
a.	Primary Role: Area‑level ownership (Anode or Cathode)
Key Responsibilities
•	Throughput, yield, scrap control
•	Capacity planning and line balancing
•	Cross‑functional coordination (QA, Maintenance, R&D)
•	Approve process changes
Digital Touchpoints
•	MES / MOM analytics
•	Production & yield dashboards
•	Historical trend analysis

Proposed PoC Use Case – [PS2.1]Multi-Lingual Voice Activated SOP/Technical Documentation Knowledge Navigator
Validate whether Industrial CLARA can function as an SOP/Technical Documentation Knowledge Navigator for shopfloor workforce—providing consistent, non-hallucinated, version-controlled responses that are easy to consume during operations.
SOP / Process Knowledge Base Retrieval 
•	Retrieval from curated repository of SOPs and process documentation.
•	Responses delivered as structured steps/checklists (Voice and text).
Knowledge Hub (FAQs) 
•	Curated FAQs for common operator questions linked to SOP/process context.
Shopfloor Touchpoints 
•	Primary: Kiosk at each zone or Handheld terminals (750 mtr. From production line within EAB zone)
•	Outside the restricted zone: Industrial CLARA can be accessible via mobile / tabs and functionality and features should differ. For example: Shift SOPs / Schedules / FAQs
•	Additionally, if operator wants to access CLARA from his home (like other HRMS apps such as E-Sparh), they are access it. In short, 
Access Restriction (Read-Only Permissions) 
•	Leverage existing access restrictions to ensure only authorized SOP/FAQ content is visible by role/zone.
Example: User Flow (PoC Experience)
1.	Operator approaches a zone kiosk (or uses handheld terminal). 
2.	Operator asks a question such as: 
o	“Show the SOP steps for shift handover for this line.”
o	“What are the key checks before starting mixing?”
o	“What do I do if I see a deviation at step X?”
3.	Industrial CLARA responds with (voice activated, multi-lingual): 
o	SOP title + version, and step-by-step guidance
o	Links/refs to the underlying SOP section (internal reference ID, not external links)
o	“FAQ quick answer” when applicable, grounded in the same approved corpus
4.	Interaction is logged for auditability (query + SOP reference used + response metadata).
Success Criteria
Knowledge Accuracy. Response quality, & Determinism
•	Answers are grounded only in the approved SOP/process/FAQ corpus (no invented steps). 
•	Quality of the voice interpretation and voice enabled response.
•	Output is consistently structured (steps/checklists), with SOP version traceability.
Permissioning
•	Operator sees only role/zone-relevant SOPs and FAQs; restricted SOPs remain inaccessible.
Usability on Shopfloor
•	Responses are concise, readable, and suitable for kiosk/handheld use.
•	Users can complete the interaction without supervisor escalation for “where do I find / what is the step” queries.
Decision Objective
The initiative represents a strategic step toward a learning-enabled factory where every worker operates with greater clarity, confidence, and safety.
At the conclusion of the PoC, leadership will be positioned to make an informed decision on whether Microsoft Foundry can serve as the long-term AI control plane for workforce intelligence within Agratas gigafactories.

