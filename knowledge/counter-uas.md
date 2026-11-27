# Counter-UAS knowledge base

## What a drone detection means
A positive drone detection indicates an uncrewed aerial vehicle (UAV) signature in the frame. A single detection is not proof of hostile intent; most drones are recreational or commercial. Treat the detection as a cue to verify, not as a confirmed threat.

## Drone vs bird vs aircraft
The most common false positives in optical drone detection are birds and distant fixed-wing aircraft. Birds flap and change silhouette frame to frame; multirotor drones hold a rigid cross/X planform and hover. Crewed aircraft are larger, follow published corridors, and squawk a transponder code. When confidence is low, cross-check motion and trajectory before escalating.

## Threat levels
- Clear: no drone signature present.
- Caution: a probable or low-confidence drone signature; verify with a second frame or sensor.
- Elevated: a confirmed drone in the monitored airspace; begin tracking and identification.
- Critical: a drone at close range or multiple drones; treat as an active incursion and follow your escalation procedure.

## Proximity and size
Optical size is a proxy for range. A drone that fills a large share of the frame is close and leaves little reaction time. A small signature high in the frame is distant and gives more time to assess. Size alone does not give absolute range without camera calibration.

## Confidence
Confidence is the model's calibrated score that the box contains a drone. High confidence with a clean, stable box is reliable; low confidence, a tiny box, or a flickering box across frames warrants human review. Confidence is not probability of hostile intent.

## Responsible use and legality
Detection is legal and defensive. Actively jamming, spoofing, or physically disabling a drone is restricted or illegal for civilians in most jurisdictions and is reserved for authorised operators. This system detects and classifies only; it does not interdict. Always follow local aviation and privacy law.

## Limitations of optical detection
Optical detection degrades at night, in fog, rain, and against cluttered backgrounds, and struggles with very small or very distant drones. It cannot see drones outside the camera's field of view. For robust coverage, combine optical detection with radar and radio-frequency sensing.

## Typical response workflow
1. Detect and log the signature with a timestamp and frame.
2. Verify it is a drone and not a bird or aircraft.
3. Track its trajectory and estimate heading.
4. Identify the operator or platform if possible.
5. Escalate to the authorised response per your site's procedure.
