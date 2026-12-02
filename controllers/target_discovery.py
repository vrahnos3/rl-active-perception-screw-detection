"""Geometry-only discovery for the fixed-orientation, four-corner inspection rig.

No database coordinates or classes enter this module. Distances use world units.
"""
from dataclasses import dataclass, field
from itertools import combinations
import numpy as np


TARGET_ONE_HOTS = {
    "left_down": [1, 0, 0, 0],
    "left_up": [0, 1, 0, 0],
    "right_down": [0, 0, 1, 0],
    "right_up": [0, 0, 0, 1],
}


def cross_scan_actions(actions):
    """Two center + endpoint crosses; each arm starts at its level's center."""
    route = []
    for level in range(2):
        if level:
            route.extend([actions.DOWN.value] * 5)
        route.append(actions.DETECT.value)
        for outward, inward in ((actions.FORWARD, actions.BACKWARD),
                                (actions.BACKWARD, actions.FORWARD),
                                (actions.LEFT, actions.RIGHT),
                                (actions.RIGHT, actions.LEFT)):
            route.extend([outward.value] * 3)
            route.append(actions.DETECT.value)
            route.extend([inward.value] * 3)
    route.extend([actions.UP.value] * 5)
    return route
# def cross_scan_actions(actions):
#     """Two center + endpoint crosses; forward arm = 6 steps, others = 3."""
#     route = []

#     for level in range(2):
#         if level:
#             route.extend([actions.DOWN.value] * 5)

#         route.append(actions.DETECT.value)

#         for outward, inward, steps in (
#             (actions.FORWARD,  actions.BACKWARD, 6),
#             (actions.BACKWARD, actions.FORWARD,  3),
#             (actions.LEFT,     actions.RIGHT,    3),
#             (actions.RIGHT,    actions.LEFT,     3),
#         ):
#             route.extend([outward.value] * steps)
#             route.append(actions.DETECT.value)
#             route.extend([inward.value] * steps)

#     route.extend([actions.UP.value] * 5)
#     return route


@dataclass
class Candidate:
    observations: list = field(default_factory=list)

    @property
    def point(self):
        return np.median([o["point"] for o in self.observations], axis=0)

    @property
    def spread(self):
        return float(max(np.linalg.norm(o["point"][:2] - self.point[:2])
                         for o in self.observations))

    @property
    def class_observations(self):
        # Holders locate sites but say nothing about screw presence/absence.
        # return [o['classification'] if 'classification' in o else o
        #         for o in self.observations
        #         if 'classification' in o or o['class'] in ('screw', 'noscrew')]
        result = []
        for o in self.observations:

            # Case 1: Holder with an attached screw/noscrew classification
            if 'classification' in o:
                result.append(o["classification"])
                continue

            # Case 2: Direct screw/noscrew observation      
            if o.get("class") in ("screw", "noscrew"):
                result.append(o)
                continue

        return result
            
            

    def verification(self, threshold, repeats):
        """Require distinct views and a single consistent high-confidence class.

        Conflicting high-confidence classes leave verification to PPO. Detector
        scores are not treated as calibrated or independent probabilities.
        """
        # high = [o for o in self.class_observations if o["confidence"] >= threshold]
        # if len(high) < repeats or len({o["class"] for o in high}) != 1:
        #     return None
        # return high[repeats - 1]

        high = []

        # Keep only high-confidence class observations
        for o in self.class_observations:
            if o["confidence"] >= threshold:
                high.append(o)

        # Not enough high-confidence observations
        if len(high) < repeats:
            return None

        # Collect all detected classes
        classes = {o["class"] for o in high}

        # More than one class means conflicting evidence
        if len(classes) != 1:
            return None

        # Return the N-th qualifying observation
        return high[repeats - 1]
    


class TargetDiscovery:
    def __init__(self, match_radius=0.025, min_views=2, alignment_tolerance=0.025):
        self.match_radius = float(match_radius)
        self.min_views = int(min_views)
        self.alignment_tolerance = float(alignment_tolerance)
        if not np.isfinite(self.match_radius) or self.match_radius <= 0 or self.min_views < 2:
            raise ValueError("Discovery needs a positive radius and at least two views")
        if not np.isfinite(self.alignment_tolerance) or self.alignment_tolerance <= 0:
            raise ValueError('Alignment tolerance must be finite and positive')
        self.candidates = []
        self.selection_report = {}

    def observe(self, detections, view, step):
        valid = []
        for det in sorted(detections, key=lambda d: float(d.get("confidence", 0)), reverse=True):
            if det.get("class") not in ("holder", "screw", "noscrew"):
                continue
            p = np.asarray(det.get("intersection_point"), dtype=float)
            confidence = float(det.get("confidence", 0))
            if p.shape != (3,) or not np.all(np.isfinite(p)) or not 0 <= confidence <= 1:
                continue
            valid.append(dict(point=p.copy(), 
                              confidence=confidence,
                              **{"class": det["class"]}, 
                              view=view, 
                              step=step,
                              bbox=det.get('bbox'), 
                              bbox_center=det.get('bbox_center')
                            )
                        )
        # Prefer holder centers for localization. Attach nested screw/noscrew
        # predictions as separate evidence, even if the holder score is higher.
        observations = []
        for obs in (o for o in valid if o['class'] == 'holder'):
            if not any(np.linalg.norm(obs['point'][:2] - o['point'][:2]) <= self.match_radius
                       for o in observations):
                observations.append(obs)
        for obs in (o for o in valid if o['class'] != 'holder'):
            matches = []
            for index, anchor in enumerate(observations):
                distance = float(np.linalg.norm(obs['point'][:2] - anchor['point'][:2]))
                bbox, center = anchor.get('bbox'), obs.get('bbox_center')
                contained = (anchor['class'] == 'holder' and bbox is not None and center is not None
                             and bbox[0] <= center[0] <= bbox[2]
                             and bbox[1] <= center[1] <= bbox[3])
                if distance <= self.match_radius or contained:
                    matches.append((distance, index))
            if matches:
                anchor = observations[min(matches)[1]]
                if anchor['class'] == 'holder' and 'classification' not in anchor:
                    anchor['classification'] = obs
            else:
                observations.append(obs)
        used = set()
        for obs in observations:
            distances = [(float(np.linalg.norm(obs["point"][:2] - c.point[:2])), i)
                         for i, c in enumerate(self.candidates) if i not in used]
            distance, index = min(distances, default=(float("inf"), -1))
            if distance <= self.match_radius:
                self.candidates[index].observations.append(obs)
                used.add(index)
            else:
                self.candidates.append(Candidate([obs]))
                used.add(len(self.candidates) - 1)

    def assign_corners(self):
        # Keep every candidate and its observations intact for diagnostics. The
        # extra-candidate filter selects a group; it never merges their points.
        points = [candidate.point for candidate in self.candidates]
        records = []
        stable_indices = []
        for index, candidate in enumerate(self.candidates):
            views = len({o['view'] for o in candidate.observations})
            spread = candidate.spread
            reason = ('insufficient_views' if views < self.min_views else
                      'position_spread' if spread > self.match_radius else 'not_selected')
            if reason == 'not_selected':
                stable_indices.append(index)
            records.append(dict(index=index, point=points[index].tolist(), views=views,
                                spread=spread, selected=False, reason=reason))
        report = self.selection_report = dict(
            stable_count=len(stable_indices), 
            filter_applied=len(stable_indices) > 4,
            alignment_tolerance=self.alignment_tolerance, 
            candidates=records,
            groups_considered=0, 
            groups_passing_separation=0,
            plausible_group_count=0, 
            plausible_groups=[], 
            selected_indices=[],
            corner_candidates={}
        )
        if len(stable_indices) < 4:
            return {}, (f"Expected 4 stable candidates; found {len(stable_indices)} "
                        f"(need >= {self.min_views} views and XY spread <= {self.match_radius})")

        if len(stable_indices) == 4:
            # Preserve the original four-candidate behavior: no new alignment gate.
            corners = self._corner_indices(stable_indices, points)
            if corners is None:
                return {}, "Ambiguous four-corner geometry in the fixed world frame"
        else:
            plausible = report['plausible_groups']
            for indices in combinations(stable_indices, 4):
                report['groups_considered'] += 1
                corners = self._corner_indices(indices, points)
                if corners is None:
                    continue
                report['groups_passing_separation'] += 1
                bl, tl, br, tr = (points[corners[name]] for name in TARGET_ONE_HOTS)
                errors = dict(left=float(abs(tl[0] - bl[0])),
                              right=float(abs(tr[0] - br[0])),
                              upper=float(abs(tl[1] - tr[1])),
                              lower=float(abs(bl[1] - br[1])))
                # Tiny epsilon accommodates subtraction at the inclusive boundary.
                if max(errors.values()) > self.alignment_tolerance + 1e-9:
                    continue
                plausible.append(dict(indices=list(indices), corners=corners,
                                      alignment_errors=errors,
                                      alignment_error=sum(errors.values()),
                                      view_support=sum(records[i]['views'] for i in indices)))
            report['plausible_group_count'] = len(plausible)
            participating = {i for group in plausible for i in group['indices']}
            for index in stable_indices:
                records[index]['reason'] = ('not_selected_by_group_ranking' if index in participating
                                           else 'no_group_passed_alignment_and_separation')
            if not plausible:
                return {}, (f"No group of four among {len(stable_indices)} stable candidates "
                            f"passed separation and alignment tolerance {self.alignment_tolerance}")
            if len(plausible) == 1:
                winner = plausible[0]
            else:
                best_error = min(group['alignment_error'] for group in plausible)
                best_support = max(group['view_support'] for group in plausible)
                geometry_winners = [group for group in plausible
                                    if abs(group['alignment_error'] - best_error) <= 1e-9]
                support_winners = [group for group in plausible if group['view_support'] == best_support]
                # Do not resolve a tie or a geometry/support disagreement arbitrarily.
                if (len(geometry_winners) != 1 or len(support_winners) != 1
                        or geometry_winners[0] is not support_winners[0]):
                    for index in participating:
                        records[index]['reason'] = 'ambiguous_group_selection'
                    return {}, (f"Ambiguous selection: {len(plausible)} groups passed alignment; "
                                "no unique group is best in both alignment and view support")
                winner = geometry_winners[0]
            corners = winner['corners']
            report['selected_alignment_errors'] = winner['alignment_errors']
            report['selected_view_support'] = winner['view_support']

        report['corner_candidates'] = dict(corners)
        report['selected_indices'] = sorted(corners.values())
        for name, index in corners.items():
            records[index].update(selected=True, reason='selected', target=name)
        return {name: self.candidates[index] for name, index in corners.items()}, None

    def _corner_indices(self, indices, points):
        """Original relative X/Y assignment and minimum row/column separation."""
        ordered = sorted(indices, key=lambda i: points[i][0])
        left_down, left_up = sorted(ordered[:2], key=lambda i: points[i][1])
        right_down, right_up = sorted(ordered[2:], key=lambda i: points[i][1])
        gap = 2 * self.match_radius
        # Are left and right clearly separated?
        #        AND
        # Are top and bottom clearly separated?
        if (points[ordered[2]][0] - points[ordered[1]][0] <= gap
                or min(points[left_up][1], points[right_up][1])
                - max(points[left_down][1], points[right_down][1]) <= gap):
            return None
        return dict(left_down=left_down, 
                    left_up=left_up,
                    right_down=right_down, 
                    right_up=right_up)
