#!/usr/bin/env python3
"""Build and strictly validate benchmark_12_magi2.json (official MAGI-2 JSON Caption format)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/share/z00893943/magi2/vllm-omni-sm2/.agents/skills/magi2-prompt-writing/scripts")
sys.path.insert(0, "/mnt/share/z00893943/magi2/vllm-omni-sm2")

import check_caption
from vllm_omni.diffusion.models.magi2.base_prompt import prepare_prompt

SRC_PATH = Path("/mnt/share/h00944024/magi2_eval_dashboard/prompts/benchmark_12_long.json")
OUT_PATH = Path("/mnt/share/h00944024/magi2_eval_dashboard/prompts/benchmark_12_magi2.json")
CAPTIONS_DIR = Path("/mnt/share/h00944024/magi2_eval_dashboard/prompts/magi2_captions")

CAPTIONS: dict[str, dict] = {
    "L01_lipsync_journalist": {
        "global_layer": {
            "context": "Public Speaking Video, stage journalist close-up",
            "description": "A 10-second single continuous take presents a female journalist delivering one commanding line on a dark minimalist stage while the camera executes a slow push-in. Low-to-moderate contrast, restrained true-to-life saturation, cool white overhead spotlight with gentle ambient fill, moderate depth of field, and a stabilized push-in keep her expression and chrome microphone sharp through her final emphatic nod.",
            "aesthetics": {
                "style": "natural documentary cinematography",
                "contrast": "Moderate dramatic contrast with open shadow detail and protected highlights on skin and chrome.",
                "saturation": "Restrained true-to-life saturation with cool white key light and faint warm amber background accents.",
                "color_scheme": "Deep charcoal and navy tones paired with crisp white highlights and muted amber stage lights.",
                "mood_atmosphere": "serious, commanding, and focused"
            },
            "audio_baseline": {
                "ambience": "Low hollow auditorium room tone with a faint continuous amplifier hum and a solitary sustained low cello note playing at a slow tempo and steady constant volume.",
                "dialogue": {
                    "language": "English",
                    "speaker_tags": ["<subject 1>"]
                }
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Vintage chrome handheld microphone with a rounded metallic mesh grille and brushed cylindrical chassis.",
                    "shape_and_color": "Silver metallic cylindrical handle topped by a ribbed chrome grille.",
                    "texture": "Polished reflective metal chassis and fine perforated mesh.",
                    "relative_size": "small within frame",
                    "position": "Held upright in <subject 1>'s left hand near lower chest level in the center foreground.",
                    "orientation": "Angled upward toward <subject 1>'s mouth."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Polished dark mahogany armchair with carved wooden armrests and firm upholstery.",
                    "shape_and_color": "Structured high-back wooden armchair in deep reddish-brown mahogany.",
                    "texture": "Smooth varnished wood grain with satin sheen.",
                    "relative_size": "large, anchoring the lower center frame",
                    "position": "Positioned center stage beneath <subject 1>.",
                    "orientation": "Facing forward toward the camera."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Sharp cool white overhead spotlight with gentle ambient fill and stable exposure.",
                "direction": "Overhead front-top key light illuminating face, shoulders, and microphone grille.",
                "shadows": "Defined soft-edged shadows under the brow and chin with retained detail.",
                "source_consistency": "Overhead spotlight and distant faint amber stage lights remain steady throughout the take."
            },
            "environment_baseline": {
                "background_setting": "Dark minimalist auditorium stage with deep shadowy space behind <object 2> punctuated by faint out-of-focus warm amber stage lights."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Female journalist in her early forties with short neatly parted dark hair, wearing a tailored navy blue blazer over a crisp white blouse, maintaining a serious focused demeanor.",
                    "position": "Seated upright on <object 2> in the center foreground.",
                    "orientation": "Facing directly toward the camera.",
                    "visual_attributes": {
                        "gender": "female",
                        "ethnicity": "Caucasian",
                        "age_group": "early forties",
                        "facial_features": "Defined jawline, focused eyes, visibly furrowed brow, composed mouth.",
                        "clothing": "Tailored navy blue blazer over a crisp white blouse.",
                        "appearance_details": "Short neatly parted dark hair catching cool overhead rim highlights."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "slow stabilized push-in from a slight low angle",
                "default_depth_of_field": "Moderate depth of field keeping <subject 1> and <object 1> sharply readable while background amber lights soften.",
                "lens_focal_length": "65mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:10.0",
                        "segment_description": "In a medium close-up with moderate depth of field, <subject 1> leans slightly forward on <object 2> while gripping <object 1> in her left hand, delivers her line, and performs event 1 with a firm closing nod as the camera pushes in smoothly. Her posture stays upright and her gaze locks ahead through the final hold while spotlight reflections gleam steadily on <object 1>.",
                        "active_background": "Dark minimalist stage with soft out-of-focus amber stage lights glowing steadily in the deep background.",
                        "camera_delta": {
                            "focus": "Moderate depth of field keeps <subject 1>'s eyes, lips, and <object 1> sharply readable.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front, at Close-up range and Low-angle height, looking at <subject 1> from the front at a 10-degree upward angle.",
                            "composition": "Centered medium close-up with <subject 1> filling the middle vertical third and <object 1> angled in the lower center foreground.",
                            "camera_movement": {"type": "dolly", "direction": "forward", "intensity": "subtle"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Adjusting slightly under <subject 1>'s left-hand grip and holding steady near her chin.",
                                "motion_detail": "Rises a few centimeters with her forward lean, produces a brief metallic glint on the grille, and settles motionless through the ending.",
                                "visible_condition": "Intact polished chrome finish reflecting a crisp cool white spotlight highlight."
                            },
                            "spatial_position": {
                                "location": "center foreground near chest and chin height",
                                "relative_size": "small within frame",
                                "orientation": "angled upright toward <subject 1>"
                            }
                        },
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Holding a stable resting state beneath <subject 1>.",
                                "motion_detail": "Remains firmly planted on the stage while supporting her shifting weight."
                            },
                            "spatial_position": {
                                "location": "lower center foreground",
                                "relative_size": "large in lower frame",
                                "orientation": "facing camera"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center foreground",
                                "relative_size": "head, shoulders, and upper torso fill center frame",
                                "orientation": "facing camera directly"
                            },
                            "action": {
                                "primary_action": "Leaning slightly forward, speaking one firm sentence into <object 1>, and giving one emphatic closing nod",
                                "body_configuration": "Seated upright on <object 2>, torso angled slightly forward, left hand gripping <object 1>, right hand resting still on the wooden armrest.",
                                "motion_detail": "Shifts forward subtly over the first second, articulates each word clearly between 00:01.6 and 00:07.6, gives a single crisp downward nod at 00:08.0, and holds still through 00:10.0.",
                                "interaction": "Left hand maintains a continuous firm grip on <object 1> while right hand rests steadily on the armrest of <object 2>.",
                                "facial_expression": "Stern focused gaze with furrowed brow, decisive lip articulation, and intense steady eye contact."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:01.0-00:08.8",
                            "trigger": "<subject 1> shifts forward on <object 2> and adjusts her grip on <object 1> while delivering her statement.",
                            "effect_outcome": "The wooden chair creaks softly, fabric rustles, a sharp metallic clink sounds from <object 1>, and <subject 1> settles into a rigid upright hold after her emphatic nod.",
                            "physics": "Weight transfer compresses the chair frame slightly while finger pressure shifts the chrome chassis."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [
                            {
                                "timestamp": "00:01.6-00:07.6",
                                "speaker": "<subject 1>",
                                "text": "True accessibility is not a privilege, it is a fundamental right.",
                                "delivery": "firm, serious, commanding lecture tone with clear articulation"
                            }
                        ],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:01.1",
                                "sound_description": "Crisp fabric rustle of heavy blazer paired with a dull wooden creak from the mahogany armchair.",
                                "visual_sync": "Aligns with <subject 1> leaning forward in <object 2>."
                            },
                            {
                                "timestamp": "00:01.4",
                                "sound_description": "Sharp metallic clink from fingers adjusting on the chrome microphone chassis.",
                                "visual_sync": "Aligns with left-hand grip adjustment on <object 1>."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L02_guitar_stage_speech": {
        "global_layer": {
            "context": "Live Music Performance, indie venue stage close-up",
            "description": "A 10-second single continuous take captures an indie male guitarist addressing an off-screen crowd under a warm overhead spotlight as the camera slowly pushes in. Low-to-moderate contrast, warm true-to-life saturation, motivated stage spotlight with soft shadow detail, moderate depth of field, and smooth forward dolly motion hold his acoustic guitar and gentle closing smile clear as applause swells.",
            "aesthetics": {
                "style": "natural documentary cinematography",
                "contrast": "Moderate stage contrast with soft open shadow detail under the jaw and protected highlights on metal frets.",
                "saturation": "Warm true-to-life saturation highlighting denim blue, sunburst wood, and warm golden string lights.",
                "color_scheme": "Warm amber and brick tones balanced with faded denim blue and crisp white t-shirt accents.",
                "mood_atmosphere": "intimate, appreciative, and warm"
            },
            "audio_baseline": {
                "ambience": "Low indoor venue room tone with the subtle electrical hum of a PA system.",
                "dialogue": {
                    "language": "English",
                    "speaker_tags": ["<subject 1>"]
                }
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Scratched sunburst acoustic guitar hanging securely across <subject 1>'s chest on a dark strap.",
                    "shape_and_color": "Classic dreadnought body with warm amber-to-brown sunburst finish and pale wood neck with silver frets.",
                    "texture": "Glossy worn lacquered wood with fine pick scratches and gleaming metallic fret wire.",
                    "relative_size": "medium across the lower center frame",
                    "position": "Strapped across <subject 1>'s torso in the lower center foreground.",
                    "orientation": "Angled diagonally upward toward screen-left."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Black dynamic handheld microphone with a matte metal mesh head and dark grip body.",
                    "shape_and_color": "Matte black tapered microphone body with dark silver spherical grille.",
                    "texture": "Matte textured metal handle and fine steel grille.",
                    "relative_size": "small within frame",
                    "position": "Held firmly in <subject 1>'s right hand near upper chest height.",
                    "orientation": "Pointed upward toward <subject 1>'s lips."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Warm dramatic overhead stage spotlight with soft ambient venue fill and stable exposure.",
                "direction": "Overhead front-top spotlight illuminating face, shoulders, and guitar frets.",
                "shadows": "Soft-edged shadows under the jaw and nose with open detail.",
                "source_consistency": "Overhead spotlight and warm out-of-focus background string lights remain steady throughout."
            },
            "environment_baseline": {
                "background_setting": "Dimly lit intimate indie music venue stage with weathered exposed brick walls and warm glowing out-of-focus string lights draped behind."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Adult male musician in his late twenties with tousled curly brown hair, wearing a faded blue denim jacket over a white t-shirt, radiating relaxed gratitude.",
                    "position": "Standing centered on stage facing the off-screen audience.",
                    "orientation": "Facing forward toward the camera.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "late twenties",
                        "facial_features": "Warm expressive eyes, natural stubble, relaxed friendly mouth.",
                        "clothing": "Faded blue denim jacket over a plain white t-shirt.",
                        "appearance_details": "Tousled curly brown hair catching warm overhead rim light."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "slow stabilized push-in on stage",
                "default_depth_of_field": "Moderate depth of field keeping <subject 1>, <object 1>, and <object 2> crisp while brick wall and string lights softly blur.",
                "lens_focal_length": "50mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:10.0",
                        "segment_description": "In a medium close-up with moderate depth of field, <subject 1> shifts his weight with <object 1> strapped across his chest, lifts <object 2> to his lips, and delivers his farewell line during event 1 as crowd applause and whistling surge. He smiles gently, closes his eyes briefly, lowers <object 2>, and holds a calm appreciative expression through the end.",
                        "active_background": "Exposed brick venue wall with glowing warm bokeh string lights remaining steady behind him.",
                        "camera_delta": {
                            "focus": "Moderate depth of field keeps <subject 1>'s face, <object 2>, and the neck of <object 1> sharply readable.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front, at Close-up range and Eye-level height, looking at <subject 1> from the front at a 0-degree angle.",
                            "composition": "Centered medium close-up with <subject 1> occupying the central third and <object 1> anchored across the lower frame.",
                            "camera_movement": {"type": "dolly", "direction": "forward", "intensity": "subtle"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Resting steadily across <subject 1>'s chest with subtle body sway.",
                                "motion_detail": "Shifts slightly as <subject 1> leans forward to speak, gleaming along its metal frets, then settles still."
                            },
                            "spatial_position": {
                                "location": "lower center foreground",
                                "relative_size": "medium across lower frame",
                                "orientation": "neck angled upward to screen-left"
                            }
                        },
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Raised close to <subject 1>'s mouth and subsequently lowered away after speaking.",
                                "motion_detail": "Lifts smoothly to lip height by 00:02.0, holds steady during speech until 00:06.2, then lowers smoothly to chest level by 00:08.0."
                            },
                            "spatial_position": {
                                "location": "center foreground near mouth, then lower chest",
                                "relative_size": "small within frame",
                                "orientation": "angled toward <subject 1>'s face"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center foreground",
                                "relative_size": "head and upper torso fill central frame",
                                "orientation": "facing camera"
                            },
                            "action": {
                                "primary_action": "Raising <object 2> to speak a warm thank-you, then lowering it with a gentle closed-eye smile",
                                "body_configuration": "Standing relaxed on stage, left hand resting lightly on the neck of <object 1>, right hand gripping <object 2>.",
                                "motion_detail": "Shoulders relax and torso leans forward slightly between 00:00.5 and 00:02.0; speaks clearly from 00:02.2 to 00:06.0; lowers <object 2> smoothly from 00:06.3 to 00:08.0 while closing eyes briefly and holding a gentle smile through 00:10.0.",
                                "interaction": "Left hand rests lightly on the wooden neck of <object 1> while right hand holds <object 2> firmly throughout.",
                                "facial_expression": "Warm appreciative gaze shifting into a soft genuine smile with a brief peaceful eye closure."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:02.0-00:09.5",
                            "trigger": "<subject 1> leans in, speaks his thank-you into <object 2>, and lowers the microphone.",
                            "effect_outcome": "The off-screen audience erupts into rising overlapping applause, loud whistling, and lively venue chatter while <subject 1> smiles warmly.",
                            "physics": "Microphone handling generates a crisp plastic tap while vocal projection cues crowd acoustic swell."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [
                            {
                                "timestamp": "00:02.2-00:06.0",
                                "speaker": "<subject 1>",
                                "text": "Thank you guys so much, have a great night.",
                                "delivery": "low, warm, sincere, and appreciative stage voice"
                            }
                        ],
                        "ambience_deltas": [
                            {
                                "timestamp_range": "00:06.0-00:10.0",
                                "ambience": "Pronounced rising swell of overlapping crowd applause, loud whistling, and lively venue chatter flooding the auditorium."
                            }
                        ],
                        "special_audio_events": [
                            {
                                "timestamp": "00:01.6",
                                "sound_description": "Soft denim fabric rustle and a distinct plastic tap on the dynamic microphone handle.",
                                "visual_sync": "Matches <subject 1> lifting <object 2> toward his lips."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L03_baseball_action": {
        "global_layer": {
            "context": "Sports Video, sunlit baseball diamond pitch and catch",
            "description": "A 10-second single continuous take from behind home plate follows a baseball batter casually throwing a baseball forward with his bare right hand while resting his bat on his left shoulder, and a squatting catcher cleanly catching it as the camera executes a slow push-in. Bright natural daylight, deep depth of field, true-to-life saturation, and stable camera movement keep both players and the ball trajectory crisp.",
            "aesthetics": {
                "style": "natural documentary sports cinematography",
                "contrast": "Moderate natural daylight contrast with open shadow detail in the catcher's gear and protected highlights on white uniforms.",
                "saturation": "Restrained true-to-life daylight saturation with rich green turf, dusty brown infield dirt, and red helmet accents.",
                "color_scheme": "Natural sunlit stadium palette of green turf, dusty tan dirt, crisp white pinstripes, and glossy red accents.",
                "mood_atmosphere": "energetic, bright, and casual"
            },
            "audio_baseline": {
                "ambience": "Loud echoing outdoor stadium ambience with distant crowd murmur.",
                "dialogue": {"language": "", "speaker_tags": []}
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "White leather baseball with neat red stitching held in <subject 1>'s bare right hand.",
                    "shape_and_color": "Small round white sphere with curved red seam stitching.",
                    "texture": "Matte scuffed leather with raised thread seams.",
                    "relative_size": "small within frame",
                    "position": "Gripped in <subject 1>'s bare right hand in the midground right-handed batter's box.",
                    "orientation": "Ready to throw forward toward <subject 2>."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Natural tan wooden baseball bat resting loosely on <subject 1>'s left shoulder.",
                    "shape_and_color": "Tapered blonde-tan hardwood bat with smooth barrel.",
                    "texture": "Satin finished natural wood grain.",
                    "relative_size": "medium relative to <subject 1>",
                    "position": "Resting across <subject 1>'s left shoulder in the midground.",
                    "orientation": "Angled upward and slightly backward over the left shoulder."
                },
                {
                    "object_id": "<object 3>",
                    "description": "Worn brown leather catcher's mitt raised in front of <subject 2>'s chest.",
                    "shape_and_color": "Thick curved dark brown leather pocket mitt with laced edges.",
                    "texture": "Supple oiled worn leather with dusty pocket.",
                    "relative_size": "medium in foreground",
                    "position": "Held open at chest height on <subject 2>'s left hand in the center-left foreground.",
                    "orientation": "Open pocket facing straight ahead toward <subject 1>."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Bright direct afternoon sunlight with open sky fill and stable exposure.",
                "direction": "High side-front sunlight illuminating the diamond, uniforms, and kicking dust.",
                "shadows": "Crisp yet open natural shadows cast onto the dusty infield dirt and green turf.",
                "source_consistency": "Steady outdoor daylight remains unchanged across the entire stadium."
            },
            "environment_baseline": {
                "background_setting": "Sunlit dusty baseball diamond with green outfield turf, brown infield dirt around home plate, white chalk batter's box lines, and distant stadium seating."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Young athletic male baseball batter with a clean-shaven face wearing a crisp white and red pinstripe polyester uniform and a glossy red plastic batting helmet.",
                    "position": "Standing in the right-handed batter's box in the center midground.",
                    "orientation": "Facing forward toward home plate and the camera.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "early twenties",
                        "facial_features": "Clean-shaven face, athletic build, focused casual eyes.",
                        "clothing": "Pristine white and red pinstripe polyester baseball uniform with glossy red batting helmet.",
                        "appearance_details": "Bare right throwing hand gripping <object 1> while left hand steadies <object 2>."
                    }
                },
                {
                    "subject_id": "<subject 2>",
                    "description": "Stocky male baseball catcher with a weathered face wearing a black padded chest protector, rigid plastic shin guards, and a dark metal catcher's mask.",
                    "position": "Squatting low behind home plate in the lower center-left foreground.",
                    "orientation": "Back partially turned to camera, facing <subject 1> in the midground.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "thirties",
                        "facial_features": "Weathered partial profile visible behind dark metal mask.",
                        "clothing": "Black padded chest protector, dark jersey, rigid black plastic shin guards, and metal mask.",
                        "appearance_details": "Wears <object 3> on left hand ready to receive the throw."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "slow stabilized push-in from behind home plate",
                "default_depth_of_field": "Deep depth of field keeping <subject 2> in foreground, <object 1> in flight, and <subject 1> in midground simultaneously legible.",
                "lens_focal_length": "35mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:10.0",
                        "segment_description": "In a sunlit medium wide shot with deep focus from behind home plate, <subject 1> steps his left foot back, winds up his right arm while keeping <object 2> on his left shoulder, and throws <object 1> straight forward in event 1 as <subject 2> shifts and snaps <object 3> shut around it with a sharp leather smack. <subject 1> then lowers <object 2> to his waist, relaxes his shoulders, and tilts his head casually through the closing hold.",
                        "active_background": "Sunlit dusty baseball diamond, green turf, and echoing stadium stands remaining steady as the camera slowly pushes in.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <subject 2>, <object 3>, the flying <object 1>, and <subject 1> sharply readable.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front, at Wide range and Eye-level height, looking at <subject 1> over <subject 2>'s shoulder from the front at a 5-degree angle.",
                            "composition": "Layered foreground-to-midground framing with <subject 2> anchored in lower-left foreground and <subject 1> centered in the midground.",
                            "camera_movement": {"type": "dolly", "direction": "forward", "intensity": "subtle"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Thrown from <subject 1>'s right hand across the midground and caught cleanly inside <object 3>.",
                                "motion_detail": "Leaves <subject 1>'s hand at 00:03.2, travels rapidly straight toward foreground along a clean arc, impacts <object 3> at 00:04.3, and remains secured inside the closed mitt.",
                                "visible_condition": "Intact white stitched baseball cleanly seated in the leather pocket of <object 3>."
                            },
                            "spatial_position": {
                                "location": "travels from center midground to lower-left foreground inside <object 3>",
                                "relative_size": "small, growing slightly as it approaches foreground",
                                "orientation": "spinning briskly forward in flight"
                            }
                        },
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Lowered smoothly from <subject 1>'s left shoulder down to waist height after the throw.",
                                "motion_detail": "Rests on shoulder through 00:05.0, then drops smoothly to waist level by 00:07.2 and settles steady."
                            },
                            "spatial_position": {
                                "location": "center midground beside <subject 1>'s left side",
                                "relative_size": "medium relative to <subject 1>",
                                "orientation": "angled diagonally downward at waist level by end"
                            }
                        },
                        {
                            "object_id": "<object 3>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Snaps firmly shut around <object 1> upon impact and absorbs slight backward recoil.",
                                "motion_detail": "Holds open target until 00:04.3, closes tightly on impact with a brief recoil, then settles securely shut."
                            },
                            "spatial_position": {
                                "location": "lower center-left foreground",
                                "relative_size": "medium in foreground",
                                "orientation": "facing <subject 1>"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center midground",
                                "relative_size": "full body fills roughly 60 percent of frame height",
                                "orientation": "facing camera"
                            },
                            "action": {
                                "primary_action": "Stepping back, throwing <object 1> straight forward with his right arm, and lowering <object 2> casually to his waist",
                                "body_configuration": "Athletic batting stance in right-handed box, left hand steadying <object 2>, right hand gripping <object 1>.",
                                "motion_detail": "Steps left foot back at 00:01.4, winds up right arm briskly, releases <object 1> cleanly at 00:03.2 with open hand follow-through, lowers <object 2> to waist between 00:05.0 and 00:07.2, relaxes shoulders, and tilts head slightly through 00:10.0.",
                                "interaction": "Releases <object 1> cleanly toward <subject 2> while retaining continuous control of <object 2> with his left hand.",
                                "facial_expression": "Focused athletic concentration during throw, relaxing into a casual easygoing tilt."
                            }
                        },
                        {
                            "subject_id": "<subject 2>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "lower center-left foreground",
                                "relative_size": "large crouching silhouette in foreground",
                                "orientation": "back partially to camera, facing <subject 1>"
                            },
                            "action": {
                                "primary_action": "Squatting ready, shifting slightly, and snapping <object 3> shut to catch <object 1>",
                                "body_configuration": "Low balanced catcher's squat with knees bent in shin guards and left arm extended presenting <object 3>.",
                                "motion_detail": "Shifts weight subtly right as <object 1> approaches, snaps <object 3> shut at 00:04.3 absorbing momentum, and holds a settled crouch through 00:10.0.",
                                "interaction": "Establishes full secure catch of <object 1> inside <object 3>.",
                                "facial_expression": "Attentive steady gaze behind the catcher's mask."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:01.4-00:05.2",
                            "trigger": "<subject 1> winds up and throws <object 1> straight forward toward home plate.",
                            "effect_outcome": "<object 1> flies cleanly into <object 3>, <subject 2> snaps the mitt shut with a sharp leather smack, and gear shifts subtly as the stadium crowd roars.",
                            "physics": "Forward ballistic flight transfers momentum into <object 3>, causing a brief backward mitt recoil and slight dust disturbance."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [
                            {
                                "timestamp_range": "00:02.6-00:10.0",
                                "ambience": "Massive roaring stadium crowd cheer erupting after an off-screen heavy ball kick, sustaining energetically across the stadium."
                            }
                        ],
                        "special_audio_events": [
                            {
                                "timestamp": "00:02.5",
                                "sound_description": "Pronounced heavy thud of a ball being kicked off-screen.",
                                "visual_sync": "Occurs during <subject 1>'s wind-up, immediately preceding the stadium roar."
                            },
                            {
                                "timestamp": "00:04.3",
                                "sound_description": "Sharp distinct leather smack as the baseball impacts the catcher's mitt, followed by faint plastic clack of protective gear.",
                                "visual_sync": "Matches the exact frame <object 1> lands inside <object 3>."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L04_frying_kitchen": {
        "global_layer": {
            "context": "Cooking Video, two-shot commercial kitchen frying study",
            "description": "A 10-second two-segment sequence cuts cleanly between two commercial kitchen frying stations, moving from pan-searing seasoned chicken over a blue gas flame to submerging breaded chicken in a deep fryer vat. Natural documentary cinematography, moderate contrast, accurate warm food tones, deep focus, and stable camera framing preserve sizzling oil physics and stainless-steel reflections across both shots.",
            "aesthetics": {
                "style": "natural documentary cinematography",
                "contrast": "Low to moderate contrast with open shadow detail and controlled specular highlights on stainless steel.",
                "saturation": "Restrained true-to-life culinary saturation highlighting golden chicken, vivid red-and-green seasoning, and bright blue gas flames.",
                "color_scheme": "Cool stainless steel and crisp white chef coat balanced with warm golden frying oil and bright flame accents.",
                "mood_atmosphere": "energetic, focused, and sensory"
            },
            "audio_baseline": {
                "ambience": "Constant low-frequency hum of commercial kitchen ventilation fans.",
                "dialogue": {"language": "", "speaker_tags": []}
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Black cast-iron skillet holding two thick golden-brown chicken pieces sizzling in shallow hot oil over a blue gas burner.",
                    "shape_and_color": "Round matte black cast-iron pan containing two golden-brown chicken breasts in shimmering amber oil.",
                    "texture": "Seasoned coarse cast iron with glistening bubbling oil surface.",
                    "relative_size": "medium in lower foreground",
                    "position": "Positioned over the stovetop gas burner in the lower center foreground of <scene 1>.",
                    "orientation": "Handle angled toward <subject 1>'s left hand."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Small stainless-steel prep bowl filled with coarse red and green seasoning blend.",
                    "shape_and_color": "Small silver round metal bowl filled with speckled red and green coarse herbs and spices.",
                    "texture": "Brushed stainless steel rim and coarse granular spice mix.",
                    "relative_size": "small in lower right foreground",
                    "position": "Resting on the stainless steel counter beside the stove in <scene 1>.",
                    "orientation": "Upright and open."
                },
                {
                    "object_id": "<object 3>",
                    "description": "Chrome wire deep-fryer basket with a bright red rubber-coated handle loaded with heavily breaded raw chicken pieces.",
                    "shape_and_color": "Rectangular silver wire mesh basket with red insulated grip filled with pale textured breaded chicken.",
                    "texture": "Rigid steel wire mesh, matte red rubber handle, and coarse flour-breaded chicken crust.",
                    "relative_size": "medium within frame",
                    "position": "Off-screen in <scene 1>, held poised directly above <object 4> at the start of <scene 2>.",
                    "orientation": "Horizontal basket aligned with the rectangular vat opening."
                },
                {
                    "object_id": "<object 4>",
                    "description": "Rectangular stainless-steel commercial deep fryer vat filled with deep shimmering golden oil.",
                    "shape_and_color": "Polished silver metal fryer well filled with translucent warm golden cooking oil.",
                    "texture": "Brushed steel edges and smooth rippling liquid oil.",
                    "relative_size": "large in lower center frame of <scene 2>",
                    "position": "Built into the adjacent frying station counter in <scene 2>.",
                    "orientation": "Aligned square to the station counter."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Bright overhead commercial fluorescent kitchen panels providing broad even illumination and stable exposure.",
                "direction": "Overhead diffuse illumination across the stove, stainless steel counters, and food.",
                "shadows": "Soft minimal shadows with open detail across uniforms and cookware.",
                "source_consistency": "Fluorescent overhead panels hold steady in <scene 1>, transitioning cleanly to warm focused overhead halogen task light in <scene 2>."
            },
            "environment_baseline": {
                "background_setting": "<scene 1>: Bustling stainless-steel commercial kitchen stovetop station with gas grates, prep counters, and overhead exhaust hood. <scene 2>: Adjacent commercial deep-frying station with stainless-steel backsplash, fryer vats, and warm overhead halogen task lamps."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Middle-aged male cook with short black hair wearing a crisp white chef's coat and a black apron, working with practiced composure.",
                    "position": "Standing behind the gas stovetop in the center foreground of <scene 1>.",
                    "orientation": "Facing slightly downward toward <object 1>.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Hispanic",
                        "age_group": "middle-aged",
                        "facial_features": "Focused dark eyes, short neatly trimmed black hair, calm set jaw.",
                        "clothing": "Crisp white double-breasted chef's coat and black waist apron.",
                        "appearance_details": "Clean steady hands handling skillet and spices."
                    }
                },
                {
                    "subject_id": "<subject 2>",
                    "description": "Younger male line cook with muscular forearms wearing a gray t-shirt with rolled-up sleeves and a heavy blue apron.",
                    "position": "Off-screen in <scene 1>, standing centered in front of <object 4> in <scene 2>.",
                    "orientation": "Facing forward and angled downward toward <object 4>.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "mid-twenties",
                        "facial_features": "Focused brow, intent gaze fixed downward on the fryer vat.",
                        "clothing": "Gray cotton t-shirt with rolled-up sleeves and heavy dark blue kitchen apron.",
                        "appearance_details": "Defined muscular forearms gripping the fryer basket handle."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "clean two-shot coverage pairing a static medium close-up with a measured right-panning close-up",
                "default_depth_of_field": "Deep depth of field keeping hands, seasoning, oil bubbling, and steam clearly readable.",
                "lens_focal_length": "50mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:04.0",
                        "segment_description": "In a static medium close-up with deep focus at <scene 1>, <subject 1> holds <object 1> over the blue gas flame, sprinkles red-and-green seasoning from <object 2> over the sizzling chicken, and gives <object 1> a practiced shake in event 1. Hot oil ripples and splashes gently inside the rim while <subject 1> settles the skillet flat on the grate before the clean cut.",
                        "active_background": "<scene 1> stainless-steel commercial stovetop and exhaust hood under bright overhead fluorescent lighting.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <subject 1>'s hands, seasoning grains, and sizzling chicken inside <object 1> crisp.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front-Right, at Close-up range and Eye-level height, looking at <subject 1> from the front-right at a 30-degree angle.",
                            "composition": "Balanced medium close-up centering <subject 1> above <object 1> with <object 2> in lower right foreground.",
                            "camera_movement": {"type": "static", "direction": "fixed", "intensity": "steady"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Chicken receives an even coat of seasoning and hot oil ripples vigorously during a short skillet shake.",
                                "motion_detail": "Shifts horizontally a few centimeters on the grate at 00:02.4, ripples golden oil against the black rim, and settles level by 00:03.5.",
                                "visible_condition": "Two golden-brown chicken pieces speckled with red and green coarse spices in bubbling shallow oil."
                            },
                            "spatial_position": {
                                "location": "lower center foreground over gas flame",
                                "relative_size": "medium in lower foreground",
                                "orientation": "level on stovetop burner"
                            }
                        },
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Holds steady on the counter as <subject 1> pinches seasoning from it.",
                                "motion_detail": "Remains completely stationary on the steel counter."
                            },
                            "spatial_position": {
                                "location": "lower right foreground",
                                "relative_size": "small",
                                "orientation": "upright"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center foreground",
                                "relative_size": "upper torso and both hands fill center frame",
                                "orientation": "angled slightly toward <object 1>"
                            },
                            "action": {
                                "primary_action": "Pinching seasoning from <object 2>, sprinkling it evenly over <object 1>, and giving the skillet one practiced shake",
                                "body_configuration": "Standing square to the range, left hand gripping skillet handle, right hand poised above the pan.",
                                "motion_detail": "Sprinkles seasoning smoothly from 00:00.4 to 00:02.1, shakes <object 1> briskly once at 00:02.4, and holds steady through 00:04.0.",
                                "interaction": "Left hand maintains continuous control of <object 1>'s handle while right fingers release seasoning onto the chicken.",
                                "facial_expression": "Calm concentrated focus directed downward at the pan."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:02.3-00:03.6",
                            "trigger": "<subject 1> shakes <object 1> across the steel gas burner grates.",
                            "effect_outcome": "Hot oil ripples and splashes gently against the inner rim while cast iron scrapes audibly on steel grates and settles flat.",
                            "physics": "Lateral inertia sloshes shallow oil around the browning chicken pieces."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:00.2",
                                "sound_description": "Sharp loud crackling and popping of hot shallow oil frying chicken in cast iron.",
                                "visual_sync": "Continuous with the sizzling pan in <object 1>."
                            },
                            {
                                "timestamp": "00:02.4",
                                "sound_description": "Metallic scraping friction of cast iron shifting against steel burner grates.",
                                "visual_sync": "Matches <subject 1> shaking <object 1>."
                            }
                        ]
                    }
                },
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:04.0-00:10.0",
                        "segment_description": "Cutting to a close-up panning right onto <scene 2> under warm overhead halogen task light, <subject 2> grips the red handle of <object 3> and lowers the breaded chicken firmly into <object 4> during event 2. The golden oil immediately erupts into a vigorous rolling boil with rising steam as <subject 2> locks the basket onto the rim and watches intently through the end.",
                        "active_background": "<scene 2> adjacent commercial deep-frying station with stainless-steel backsplash under warm focused halogen task lamps.",
                        "lighting_delta": "Focused warm overhead halogen task lighting illuminates the fryer vat, golden oil bubbles, and rising steam plumes.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <subject 2>'s forearms, <object 3>, and the rolling oil boil inside <object 4> sharply defined.",
                            "camera_position": "Relative to <subject 2>, the camera sits Front-Left, at Close-up range and Eye-level height, looking at <subject 2> from the front-left at a 30-degree angle.",
                            "composition": "Dynamic close-up panning right onto <subject 2> centered above <object 4> with full view of basket immersion.",
                            "camera_movement": {"type": "pan", "direction": "right", "intensity": "subtle"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 3>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Lowered smoothly from above the vat into full submersion inside <object 4> and latched securely onto the rear rim.",
                                "motion_detail": "Descends steadily from 00:04.6 to 00:06.2, clicks firmly onto the vat bracket, and remains submerged through 00:10.0.",
                                "visible_condition": "Red rubber handle stays clearly visible above the frothing golden oil while breaded chicken cooks beneath the boiling surface."
                            },
                            "spatial_position": {
                                "location": "center lower foreground inside <object 4>",
                                "relative_size": "medium within frame",
                                "orientation": "submerged level with red handle angled toward front"
                            }
                        },
                        {
                            "object_id": "<object 4>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Transitions from calm shimmering oil to a vigorous rolling boil with steady rising steam.",
                                "motion_detail": "Erupts at 00:05.2 as breaded chicken enters, sustaining dense golden bubbling and coherent upward steam plumes through 00:10.0.",
                                "visible_condition": "Vigorous foaming oil surface brightly lit by warm overhead halogen light."
                            },
                            "spatial_position": {
                                "location": "lower center foreground",
                                "relative_size": "large in lower frame",
                                "orientation": "rectangular vat square to counter"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 2>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center midground behind <object 4>",
                                "relative_size": "upper body and muscular forearms fill center frame",
                                "orientation": "facing forward and looking down into <object 4>"
                            },
                            "action": {
                                "primary_action": "Firmly lowering <object 3> into <object 4> and leaning forward to monitor the vigorous boil",
                                "body_configuration": "Standing square behind the fryer station, muscular right forearm gripping the red handle of <object 3>, shoulders slightly tense.",
                                "motion_detail": "Lowers <object 3> steadily from 00:04.6 to 00:06.2, locks the basket securely onto the vat rim, releases slightly, and leans forward watching intently through 00:10.0.",
                                "interaction": "Maintains one firm controlled grip on <object 3> until the wire basket locks cleanly onto <object 4>.",
                                "facial_expression": "Intent watchful focus with furrowed brow."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 2",
                            "timestamp_range": "00:04.6-00:08.5",
                            "trigger": "<subject 2> lowers <object 3> loaded with breaded chicken into the hot oil of <object 4>.",
                            "effect_outcome": "The wire basket clatters onto the vat bracket and the oil erupts into a deep roaring rolling boil with rising steam while <subject 2> holds a steady watching stance.",
                            "physics": "Rapid moisture vaporization from the cold breading drives intense turbulent bubbling and upward steam convection."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [
                            {
                                "timestamp_range": "00:04.0-00:10.0",
                                "ambience": "Deep roaring vigorous bubbling of a commercial deep fryer replacing the shallow pan sizzle over steady ventilation fan hum."
                            }
                        ],
                        "special_audio_events": [
                            {
                                "timestamp": "00:05.2",
                                "sound_description": "Explosive surging fry roar as breaded chicken hits deep hot oil.",
                                "visual_sync": "Matches <object 3> submerging into <object 4>."
                            },
                            {
                                "timestamp": "00:06.2",
                                "sound_description": "Distinct metallic clatter of the wire basket locking onto the stainless-steel vat rim.",
                                "visual_sync": "Matches <object 3> seating onto <object 4>."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L05_surfing_to_station": {
        "global_layer": {
            "context": "Sports and Transit Contrast, ocean surfing cut to railway hall",
            "description": "A 10-second two-segment sequence cuts cleanly from a sunlit ocean surfer carving a massive turquoise wave to a low-angle view inside a cavernous railway hall featuring a PA speaker and glowing amber LED sign reading DEPARTURES. Natural documentary cinematography, deep depth of field, and clear camera motion preserve spray physics, legible amber LED text, and the startling flight of a grey pigeon.",
            "aesthetics": {
                "style": "natural documentary cinematography",
                "contrast": "Moderate natural contrast with bright sunlit water highlights in the first shot and open architectural shadow detail in the second shot.",
                "saturation": "Restrained true-to-life saturation with vivid turquoise water, yellow surfboard, and warm amber LED text against cool grey stone.",
                "color_scheme": "Turquoise, sunlit white foam, and yellow in the beach shot cutting to cool iron grey, stone, and glowing amber LED accents in the station.",
                "mood_atmosphere": "exhilarating shifting to cavernous and alert"
            },
            "audio_baseline": {
                "ambience": "Loud roaring crash of ocean waves and rhythmic water slicing with faint distant beach crowd cheers.",
                "dialogue": {"language": "", "speaker_tags": []}
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Glossy bright yellow shortboard surfboard cutting across the face of a turquoise ocean wave.",
                    "shape_and_color": "Sleek pointed yellow surfboard with polished wet deck.",
                    "texture": "Smooth glossy fiberglass coated in gleaming water sheen.",
                    "relative_size": "medium beneath <subject 1>",
                    "position": "Under <subject 1>'s feet in the center of <scene 1>.",
                    "orientation": "Angled diagonally downward along the wave face toward screen-right."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Dual-horn black metallic public address speaker mounted high on a wrought-iron column with a small red indicator light on its base.",
                    "shape_and_color": "Matte black double-coned metal PA horn speaker with compact dark housing and small circular indicator lens.",
                    "texture": "Weathered matte painted metal and smooth indicator glass.",
                    "relative_size": "medium in upper center frame of <scene 2>",
                    "position": "Off-screen in <scene 1>, mounted high at center of <scene 2> next to <object 3>.",
                    "orientation": "Dual horns angled outward and slightly downward over the concourse."
                },
                {
                    "object_id": "<object 3>",
                    "description": "Massive dark rectangular railway digital display board glowing with crisp amber LED text reading DEPARTURES.",
                    "shape_and_color": "Wide black metal display housing with bright amber-orange LED dot-matrix header text.",
                    "texture": "Matte black metal frame with luminous glass LED panel.",
                    "relative_size": "large in upper center-right of <scene 2>",
                    "position": "Off-screen in <scene 1>, suspended high beside <object 2> in <scene 2>.",
                    "orientation": "Front-facing directly toward the concourse and camera."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Bright midday coastal sunlight casting gleaming highlights across water and foam in <scene 1>, with stable exposure.",
                "direction": "High overhead midday sun illuminating the wave face and surfer.",
                "shadows": "Crisp sunlit highlights and open aqua shadows in the curling wave.",
                "source_consistency": "Steady midday sun in <scene 1>, switching cleanly to diffuse overcast skylight and warm interior fixtures in <scene 2>."
            },
            "environment_baseline": {
                "background_setting": "<scene 1>: Massive shimmering turquoise ocean wave with crashing white foam and a distant golden sandy beach dotted with tiny spectators and red and blue umbrellas. <scene 2>: Cavernous historic railway station hall with towering wrought-iron columns, steel roof beams, polished grey stone floor, and out-of-focus winter travelers rolling suitcases below."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Young athletic male surfer with sun-bleached blonde hair wearing a snug black neoprene wetsuit, carving dynamically on <object 1>.",
                    "position": "Centered on the turquoise wave face in <scene 1>.",
                    "orientation": "Crouched in three-quarter profile riding toward screen-right.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "early twenties",
                        "facial_features": "Sun-tanned focused face with determined eyes.",
                        "clothing": "Skin-tight black full-length neoprene wetsuit.",
                        "appearance_details": "Wet sun-bleached blonde hair swept back by ocean wind."
                    }
                },
                {
                    "subject_id": "<subject 2>",
                    "description": "Grey city pigeon with dark wing bars perched on a steel overhead beam near <object 2>.",
                    "position": "Off-screen in <scene 1>, perched on the upper-left steel beam near <object 2> at the start of <scene 2>.",
                    "orientation": "Profile facing toward screen-right.",
                    "visual_attributes": {
                        "gender": "",
                        "ethnicity": "",
                        "age_group": "adult bird",
                        "facial_features": "Small dark eyes and short beak.",
                        "clothing": "",
                        "appearance_details": "Smooth grey plumage with iridescent neck band and dark wing bars."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "clean two-shot contrast pairing a constant lateral water track with a slow low-angle upward tilt",
                "default_depth_of_field": "Deep depth of field preserving surfer form, wave spray, and crisp DEPARTURES LED lettering.",
                "lens_focal_length": "35mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:04.0",
                        "segment_description": "In a wide lateral tracking shot with deep focus across <scene 1>, <subject 1> crouches low on <object 1> carving aggressively down the turquoise wave face and executes a sharp back-foot cutback in event 1. A high sweeping fan of white water spray arcs cleanly into the air while <subject 1> holds balanced momentum across the wave before the clean cut.",
                        "active_background": "<scene 1> crashing white ocean foam behind the wave and distant golden beach lined with red and blue umbrellas moving in steady lateral parallax.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <subject 1>, <object 1>, and the arcing spray sharply defined.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front-Right, at Wide range and Eye-level height, looking at <subject 1> from the front-right at a 35-degree angle.",
                            "composition": "Wide lateral tracking keeping <subject 1> centered as he travels toward screen-right with strong coastal background parallax.",
                            "camera_movement": {"type": "truck", "direction": "right", "intensity": "moderate"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Carves swiftly across the turquoise wave face and pivots sharply on its tail edge.",
                                "motion_detail": "Glides rapidly toward screen-right, banks steeply at 00:01.8 throwing a high spray sheet, and stabilizes cleanly along the lower wave trough by 00:03.6.",
                                "visible_condition": "Glossy yellow board clearly visible beneath <subject 1>'s feet through bright white spray."
                            },
                            "spatial_position": {
                                "location": "center midground on wave face",
                                "relative_size": "medium within frame",
                                "orientation": "angled forward toward screen-right"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center midground",
                                "relative_size": "full body fills about 45 percent of frame height",
                                "orientation": "three-quarter profile riding screen-right"
                            },
                            "action": {
                                "primary_action": "Carving rapidly down the wave face on <object 1> and shifting weight hard onto his back foot to throw a high spray",
                                "body_configuration": "Low athletic surf crouch with bent knees, arms extended wide for balance, torso twisted into the turn.",
                                "motion_detail": "Drives fast along the face from 00:00.0 to 00:01.7, snaps weight back onto rear foot at 00:01.8 launching a sweeping spray fan, and recovers balanced crouch through 00:04.0.",
                                "interaction": "Both feet maintain firm planted contact on <object 1> throughout the carve.",
                                "facial_expression": "Focused energetic concentration looking along the wave path."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:01.8-00:03.6",
                            "trigger": "<subject 1> abruptly shifts his weight onto his back foot to carve the rail of <object 1>.",
                            "effect_outcome": "A high coherent fan of white water spray arcs cleanly above the wave crest while <subject 1> holds steady forward speed.",
                            "physics": "Board rail displacement shears surface water upward into one sweeping parabolic spray sheet."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:01.8",
                                "sound_description": "Pronounced rhythmic swoosh and sharp water hiss as the surfboard rail slices through the wave.",
                                "visual_sync": "Aligns with <subject 1>'s sharp back-foot carve and water spray."
                            }
                        ]
                    }
                },
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:04.0-00:10.0",
                        "segment_description": "Cutting to a low-angle upward tilt inside <scene 2>, <object 2> hangs beside <object 3>, whose front-facing digital display clearly shows glowing amber LED text reading DEPARTURES from 00:04.0 to 00:10.0. In event 2, the small red indicator light on <object 2> illuminates alongside a double PA chime, causing <subject 2> to burst into flight from the steel beam while travelers roll suitcases below.",
                        "active_background": "<scene 2> towering wrought-iron railway hall columns and out-of-focus winter travelers rolling suitcases across polished grey stone tiles below.",
                        "lighting_delta": "Diffuse cool skylight from high station arches blended with warm interior architectural lamps and bright amber LED glow from <object 3>.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <object 2>, the amber LED text DEPARTURES on <object 3>, and <subject 2> cleanly legible.",
                            "camera_position": "Relative to <object 2>, the camera sits Front, at Medium range and Low-angle height, looking at <object 2> from the front at a 35-degree upward angle.",
                            "composition": "Architectural low-angle framing centering <object 2> beside <object 3> with concourse depth receding below.",
                            "camera_movement": {"type": "tilt", "direction": "up", "intensity": "subtle"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Small red indicator light on its base switches cleanly on at 00:05.6 and glows steadily.",
                                "motion_detail": "Speaker housing remains fixed on the wrought-iron column while its indicator LED illuminates sharply.",
                                "visible_condition": "Black dual-horn speaker intact with a bright glowing red indicator dot active from 00:05.6 through 00:10.0."
                            },
                            "spatial_position": {
                                "location": "upper center foreground",
                                "relative_size": "medium within frame",
                                "orientation": "horns angled outward over the hall"
                            }
                        },
                        {
                            "object_id": "<object 3>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Displays crisp steady amber LED lettering reading DEPARTURES throughout the segment.",
                                "motion_detail": "Remains solidly mounted and motionless with clear readable LED typography."
                            },
                            "spatial_position": {
                                "location": "upper center-right midground",
                                "relative_size": "large within upper frame",
                                "orientation": "front-facing directly toward camera"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 2>",
                            "timestamp": "00:04.0-00:09.2",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "upper left steel beam, flying diagonally toward upper right",
                                "relative_size": "small within upper frame",
                                "orientation": "facing screen-right, then climbing upward right"
                            },
                            "action": {
                                "primary_action": "Startling at the PA chime and abruptly taking flight off the steel beam across the upper hall",
                                "body_configuration": "Compact perched posture transitioning to outstretched flapping grey wings.",
                                "motion_detail": "Rests on beam from 00:04.0 to 00:05.8, pushes off cleanly at 00:05.9 with brisk wingbeats, and exits cleanly toward upper screen-right by 00:09.2.",
                                "interaction": "Separates cleanly from the steel beam upon takeoff.",
                                "facial_expression": "Alert avian posture."
                            }
                        }
                    ],
                    "text_render": [
                        {
                            "text": "DEPARTURES",
                            "timestamp": "00:04.0-00:10.0",
                            "location": "upper center-right header of <object 3>",
                            "size": "large bold display lettering clearly legible across the frame",
                            "color": "glowing amber-orange LED against dark matte black display",
                            "font": "clean uppercase sans-serif dot-matrix LED display font",
                            "appearance_details": "Front-facing luminous text mounted solidly on <object 3>, continuously readable throughout the segment."
                        }
                    ],
                    "causal_events": [
                        {
                            "event_id": "event 2",
                            "timestamp_range": "00:05.6-00:09.2",
                            "trigger": "The red indicator light on <object 2> turns on and a sharp double PA chime echoes through the hall.",
                            "effect_outcome": "<subject 2> bursts off the steel beam in brisk flight toward the upper right while booming muffled PA announcements echo over rolling suitcases.",
                            "physics": "Sudden acoustic impulse startles the perched bird into rapid lift-generating wingbeats."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [
                            {
                                "timestamp_range": "00:04.0-00:10.0",
                                "ambience": "Cavernous echoing railway transit hall ambience with heavy rhythmic rolling suitcase wheels, overlapping footsteps on stone tiles, and a booming muffled male PA announcement."
                            }
                        ],
                        "special_audio_events": [
                            {
                                "timestamp": "00:05.6",
                                "sound_description": "Sharp distinct double electronic PA chime ringing across the vaulted hall.",
                                "visual_sync": "Matches the red indicator light illuminating on <object 2>."
                            },
                            {
                                "timestamp": "00:05.9",
                                "sound_description": "Brief fluttering wingbeats echoing lightly overhead.",
                                "visual_sync": "Matches <subject 2> lifting off the steel beam."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L06_rain_driving_night": {
        "global_layer": {
            "context": "Vehicle Travel Video, nighttime heavy rain driving sequence",
            "description": "A 10-second two-segment sequence cuts cleanly from a static back-seat interior view of a driver steering through heavy rain to a wide exterior tracking shot following his dark gray sedan speeding down a flooded asphalt road at night. Motivated amber streetlights and cool blue moonlight, open shadow detail, deep depth of field, and smooth exterior tracking preserve wiper arcs, taillight reflections, and tire water spray.",
            "aesthetics": {
                "style": "natural documentary nighttime cinematography",
                "contrast": "Moderate night contrast with open dark-area detail, glowing red taillights, and passing warm orange streetlight highlights.",
                "saturation": "Restrained nighttime saturation balancing cool blue moonlight, wet charcoal asphalt, warm amber cabin sweeps, and crimson taillight reflections.",
                "color_scheme": "Cool midnight blue and wet charcoal accented by warm orange streetlights and vivid red taillight reflections.",
                "mood_atmosphere": "moody, immersive, and steady"
            },
            "audio_baseline": {
                "ambience": "Muffled steady car engine rumble, continuous rain drumming on the metal roof, and a slow-tempo ambient synthesizer drone layered with a subtle sustained rhythmic bass pulse at constant even volume.",
                "dialogue": {"language": "", "speaker_tags": []}
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Dark gray four-door sedan with dark gray textured fabric interior seats, black steering wheel, rubber windshield wipers, and glowing red taillights.",
                    "shape_and_color": "Modern dark gray metallic sedan body with matte black interior cabin trim and bright red rear taillights.",
                    "texture": "Rain-beaded metallic paint, textured dark gray fabric upholstery, and glossy wet glass.",
                    "relative_size": "enclosing foreground cabin in <scene 1>; large vehicle filling center midground in <scene 2>",
                    "position": "Interior cabin framing <subject 1> in <scene 1>; traveling rapidly forward along the slick asphalt road in <scene 2>.",
                    "orientation": "Heading forward down the wet nighttime road."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Dim nighttime car cabin periodically washed by warm orange overhead streetlights with soft ambient fill and stable exposure.",
                "direction": "Intermittent warm overhead-front passing streetlights sweeping across the windshield and <subject 1>'s shoulders.",
                "shadows": "Soft dark interior shadows with readable seat fabric and leather jacket detail.",
                "source_consistency": "Warm passing streetlights maintain steady cadence in <scene 1>, shifting to cool blue nighttime moonlight and glowing red taillights in <scene 2>."
            },
            "environment_baseline": {
                "background_setting": "<scene 1>: Dim interior cabin of <object 1> viewed from the back seat looking forward through a rain-pelted windshield onto a dark wet roadway lined with warm orange streetlights. <scene 2>: Flooded slick black asphalt road under thick falling sheets of rain and cool blue nighttime moonlight with dark roadside trees passing in motion."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Adult man with short dark hair wearing a black leather jacket, seated calmly in the driver's seat gripping the black steering wheel.",
                    "position": "Seated in the front-left driver's seat of <object 1> in <scene 1>.",
                    "orientation": "Rear-three-quarter view facing forward toward the windshield.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "thirties",
                        "facial_features": "Short dark hair and focused partial side profile facing the road.",
                        "clothing": "Fitted black leather jacket with subtle sheen.",
                        "appearance_details": "Both hands firmly positioned on the black steering wheel."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "clean two-shot coverage pairing a static interior back-seat view with a smooth forward exterior tracking shot",
                "default_depth_of_field": "Deep depth of field keeping driver, steering wheel, sweeping wipers, and wet road reflections readable.",
                "lens_focal_length": "35mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:04.0",
                        "segment_description": "In a static medium over-the-shoulder shot from the back seat inside <scene 1>, <subject 1> grips the steering wheel of <object 1> and steers gently left while rubber wipers sweep heavy rain clear during event 1. Warm orange streetlight beams wash rhythmically across his leather shoulders and dark gray seat fabric through the clean cut.",
                        "active_background": "<scene 1> rain-pelted front windshield looking onto a dark road illuminated periodically by passing orange streetlights.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <subject 1>'s shoulders, hands on the wheel, and the sweeping wiper blades on the windshield readable.",
                            "camera_position": "Relative to <subject 1>, the camera sits Rear-Right, at Medium range and Eye-level height, looking at <subject 1> from the rear-right at a 25-degree angle.",
                            "composition": "Framed over-the-shoulder from the back seat with <subject 1> in left-center foreground and the rain-streaked windshield spanning the upper center.",
                            "camera_movement": {"type": "static", "direction": "fixed", "intensity": "steady"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Windshield wipers sweep heavy raindrops clear in steady rhythmic arcs while the steering wheel turns slightly left.",
                                "motion_detail": "Wiper blades complete three rhythmic back-and-forth sweeps across the glass while passing amber light moves smoothly across the cabin.",
                                "visible_condition": "Raindrops bead and streak rapidly across the glass between each clean wiper sweep."
                            },
                            "spatial_position": {
                                "location": "enclosing foreground interior cabin",
                                "relative_size": "fills entire frame",
                                "orientation": "moving forward along road"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "left-center foreground in driver's seat",
                                "relative_size": "back of head, shoulders, and hands fill left-center third",
                                "orientation": "facing forward toward windshield"
                            },
                            "action": {
                                "primary_action": "Gripping the steering wheel firmly and steering gently left through heavy rain",
                                "body_configuration": "Seated upright in the driver's seat, both hands holding the steering wheel rim steadily.",
                                "motion_detail": "Rotates steering wheel smoothly a few degrees left between 00:01.0 and 00:03.2, holding controlled course through 00:04.0.",
                                "interaction": "Both hands maintain continuous firm grip on the black steering wheel of <object 1>.",
                                "facial_expression": "Calm attentive road focus in partial profile."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:00.5-00:03.8",
                            "trigger": "Heavy rain pelts the windshield of <object 1> as the wiper blades cycle rhythmically.",
                            "effect_outcome": "Each rubber sweep clears a curved transparent arc across the glass accompanied by a steady rubbery squeak and swish.",
                            "physics": "Blade contact pushes sheets of rainwater outward toward the glass edges."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:00.8",
                                "sound_description": "Rhythmic rubbery squeak and swish of windshield wipers sweeping wet glass.",
                                "visual_sync": "Synchronized with the wiper blade sweeps across the windshield of <object 1>."
                            }
                        ]
                    }
                },
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:04.0-00:10.0",
                        "segment_description": "Cutting to a wide exterior tracking shot in <scene 2>, <object 1> drives rapidly forward through thick sheets of nighttime rain under cool blue moonlight while glowing red taillights reflect vividly on the flooded asphalt. In event 2, the spinning rear tires throw a continuous pronounced spray of water into the air as the sedan speeds steadily ahead through the ending.",
                        "active_background": "<scene 2> flooded black asphalt roadway, thick falling rain streaks, and dark roadside trees streaming backward in steady tracking parallax.",
                        "lighting_delta": "Cool blue nighttime ambient moonlight illuminates falling rain sheets while vivid red taillight glow reflects across the flooded asphalt.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <object 1>, glowing red taillights, wet road reflections, and rear tire spray clearly defined.",
                            "camera_position": "Relative to <object 1>, the camera sits Rear-Left, at Wide range and Low-angle height, looking at <object 1> from the rear-left at a 35-degree angle.",
                            "composition": "Wide exterior tracking shot with <object 1> traveling briskly forward across center frame and vibrant crimson reflections stretching across the lower wet road.",
                            "camera_movement": {"type": "truck", "direction": "forward alongside vehicle", "intensity": "moderate"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Speeds steadily forward through the flooded roadway, trailing thick rear tire spray and vivid red road reflections.",
                                "motion_detail": "Travels briskly forward with spinning wheels and measurable background parallax from 00:04.0 through 00:10.0.",
                                "visible_condition": "Dark gray metallic exterior drenched in glistening rain with bright red taillights glowing steadily."
                            },
                            "spatial_position": {
                                "location": "center midground on wet roadway",
                                "relative_size": "large within center frame",
                                "orientation": "rear-three-quarter angle driving forward toward screen-right"
                            }
                        }
                    ],
                    "alive_subjects": [],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 2",
                            "timestamp_range": "00:04.2-00:10.0",
                            "trigger": "The rapidly spinning rear tires of <object 1> roll continuously across the flooded asphalt road.",
                            "effect_outcome": "A pronounced continuous plume of water spray rises behind the rear wheels while loud wet tire splashing and hissing cut through the downpour.",
                            "physics": "Tire tread displacement ejects standing road water backward and upward into a dense mist trail."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [
                            {
                                "timestamp_range": "00:04.0-00:10.0",
                                "ambience": "Loud aggressive exterior splashing and hissing of wet tires rolling over flooded asphalt cutting sharply through heavy outdoor downpour, over the steady slow-tempo synth drone and bass pulse."
                            }
                        ],
                        "special_audio_events": []
                    }
                }
            ]
        }
    },

    "L07_chinese_rain_city": {
        "global_layer": {
            "context": "Urban Night Cinema, rainy neon street backward tracking",
            "description": "A 10-second single continuous backward tracking shot follows an adult Asian man walking steadily toward the camera along a crowded neon-lit city street in steady rain while a deep Chinese off-screen voice-over narrates. Motivated pink, cyan, and yellow storefront neon signs including 夜市 and RAMEN, open night shadow detail, moderate depth of field, and smooth backward tracking preserve his closed-lip stoic expression and sweeping headlight reflections.",
            "aesthetics": {
                "style": "naturalistic urban night cinematography",
                "contrast": "Moderate nocturnal contrast with readable dark wool texture, bright protected neon signage, and shimmering wet pavement reflections.",
                "saturation": "Controlled rich neon accents in pink, cyan, and yellow balanced against neutral skin tones and dark charcoal clothing.",
                "color_scheme": "Wet charcoal and midnight blue street tones illuminated by vibrant pink, cyan, and yellow storefront neon signs.",
                "mood_atmosphere": "reflective, moody, and atmospheric"
            },
            "audio_baseline": {
                "ambience": "Constant loud patter of rain striking wet pavement and umbrellas, low continuous murmur of a bustling city crowd, and a slow atmospheric synthesizer drone with a steady rhythmic low-frequency bass pulse at even volume.",
                "dialogue": {
                    "language": "Chinese",
                    "speaker_tags": ["Narrator"]
                }
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Tall glowing vertical neon storefront sign mounted along the left avenue facade displaying vibrant pink and yellow illuminated Chinese characters reading 夜市.",
                    "shape_and_color": "Vertical rectangular neon sign box glowing bright pink and warm yellow against the wet dark building facade.",
                    "texture": "Luminous neon glass tubing and rain-streaked metal housing.",
                    "relative_size": "medium vertical landmark in left midground",
                    "position": "Mounted along the left storefront facade in the midground behind <subject 1>.",
                    "orientation": "Front-facing clearly toward the street and camera."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Glowing vertical neon shop sign mounted on the right avenue facade displaying crisp cyan illuminated letters reading RAMEN.",
                    "shape_and_color": "Vertical neon storefront sign glowing bright cyan-blue along the right side of the street.",
                    "texture": "Luminous neon tube lettering with wet glossy metal backing.",
                    "relative_size": "medium vertical landmark in right midground",
                    "position": "Mounted along the right storefront facade in the midground behind <subject 1>.",
                    "orientation": "Front-facing clearly toward the street and camera."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Motivated colorful neon storefront lights providing strong directional rim backlight with soft ambient street fill and stable exposure.",
                "direction": "Multi-directional storefront neon backlight and side glow catching rain streaks and wet hair.",
                "shadows": "Open nocturnal shadows retaining clear facial contours and dark charcoal wool coat detail.",
                "source_consistency": "Steady overhead neon signs hold constant luminance while a passing vehicle casts one brief white headlight sweep across <subject 1>'s face near the end."
            },
            "environment_baseline": {
                "background_setting": "Deeply layered bustling rainy urban avenue at night packed with glowing pink, cyan, and yellow vertical neon signs including <object 1> and <object 2>, rain-slicked pavement mirroring neon colors, and blurred pedestrians carrying transparent and black umbrellas."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Adult Asian man in his early thirties with short damp black hair wearing a dark charcoal wool trench coat over a black turtleneck, walking with quiet stoic intensity.",
                    "position": "Centered on the wet urban pavement walking directly toward the camera.",
                    "orientation": "Facing straight ahead toward the camera.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "East Asian",
                        "age_group": "early thirties",
                        "facial_features": "Damp skin, focused dark eyes fixed forward, completely closed composed lips.",
                        "clothing": "Heavy dark charcoal wool trench coat over a fitted black turtleneck.",
                        "appearance_details": "Short damp black hair catching cyan and pink neon edge highlights."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "smooth stabilized backward tracking shot matching walking pace",
                "default_depth_of_field": "Moderate depth of field keeping <subject 1> sharp and <object 1> and <object 2> clearly legible while distant pedestrians soften.",
                "lens_focal_length": "50mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:10.0",
                        "segment_description": "In a backward tracking medium shot with moderate depth of field, <subject 1> walks steadily forward with lips completely closed along the neon-lit avenue past <object 1> displaying 夜市 and <object 2> displaying RAMEN (both readable from 00:00.0 to 00:10.0) while Narrator delivers a Chinese voice-over. In event 1, <subject 1> briefly lowers his head and grips his heavy coat lapel with his right hand as passing white vehicle headlights sweep cleanly across his face.",
                        "active_background": "Crowded rain-slicked neon city avenue with glowing reflections, falling rain backlit by storefronts, and blurred umbrella-carrying pedestrians receding smoothly.",
                        "lighting_delta": "A passing vehicle's bright white headlights sweep smoothly across <subject 1>'s face from 00:07.2 to 00:09.0 before returning to steady neon ambient lighting.",
                        "camera_delta": {
                            "focus": "Moderate depth of field keeps <subject 1>'s face, right hand on his lapel, and midground signs <object 1> and <object 2> cleanly readable.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front, at Medium range and Eye-level height, looking at <subject 1> from the front at a 0-degree angle.",
                            "composition": "Centered backward tracking with <subject 1> framed mid-chest up in center foreground and vertical neon signs <object 1> and <object 2> flanking left and right.",
                            "camera_movement": {"type": "dolly", "direction": "backward", "intensity": "moderate"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Glows steadily in pink and yellow neon while receding smoothly in tracking parallax.",
                                "motion_detail": "Drifts gradually backward on screen-left at constant walking pace, remaining readable throughout."
                            },
                            "spatial_position": {
                                "location": "midground screen-left above storefronts",
                                "relative_size": "medium vertical sign",
                                "orientation": "front-facing toward camera"
                            }
                        },
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Glows steadily in bright cyan neon while receding smoothly in tracking parallax.",
                                "motion_detail": "Drifts gradually backward on screen-right at constant walking pace, remaining readable throughout."
                            },
                            "spatial_position": {
                                "location": "midground screen-right above storefronts",
                                "relative_size": "medium vertical sign",
                                "orientation": "front-facing toward camera"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center foreground",
                                "relative_size": "upper body fills central frame",
                                "orientation": "facing straight toward camera"
                            },
                            "action": {
                                "primary_action": "Walking steadily forward through steady rain with closed lips and gripping his wool coat lapel with his right hand",
                                "body_configuration": "Upright purposeful walking stride, shoulders squared against the chill, lips continuously closed.",
                                "motion_detail": "Maintains even rhythmic forward steps throughout; lowers chin briefly at 00:04.5, raises right hand to firmly grip and pull his coat lapel close to his neck by 00:05.6, then lifts gaze intensely ahead through 00:10.0.",
                                "interaction": "Right hand establishes a firm continuous grip on his charcoal wool trench coat lapel.",
                                "facial_expression": "Stoic reflective expression with intense forward gaze and completely closed motionless lips."
                            }
                        }
                    ],
                    "text_render": [
                        {
                            "text": "夜市",
                            "timestamp": "00:00.0-00:10.0",
                            "location": "vertical glowing sign <object 1> on left midground storefront",
                            "size": "clearly readable medium vertical neon lettering",
                            "color": "vibrant pink and warm yellow glowing neon",
                            "font": "bold traditional neon signboard Chinese characters",
                            "appearance_details": "Illuminated front-facing neon sign mounted on <object 1> visible through steady rain."
                        },
                        {
                            "text": "RAMEN",
                            "timestamp": "00:00.0-00:10.0",
                            "location": "vertical glowing sign <object 2> on right midground storefront",
                            "size": "clearly readable medium vertical neon lettering",
                            "color": "bright glowing cyan neon",
                            "font": "clean bold uppercase sans-serif neon tubing",
                            "appearance_details": "Illuminated front-facing neon sign mounted on <object 2> visible through steady rain."
                        }
                    ],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:04.5-00:09.2",
                            "trigger": "<subject 1> pulls his coat collar tight against the cold rain while a vehicle passes nearby on the slick road.",
                            "effect_outcome": "Heavy wool fabric rustles audibly, crisp white headlight beams sweep brightly across his face, and wet tire hiss fades into the rain.",
                            "physics": "Directional moving vehicle headlamps cast a brief travelling specular highlight across wet skin and wool."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [
                            {
                                "timestamp": "00:01.2-00:05.8",
                                "speaker": "Narrator",
                                "text": "城市的雨，仿佛永远不会停歇。",
                                "delivery": "deep, reflective, unhurried male off-screen voice-over"
                            }
                        ],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:01.0",
                                "sound_description": "Distinct rhythmic wet splashing footsteps on rain-slicked pavement.",
                                "visual_sync": "Matches <subject 1>'s steady forward walking stride."
                            },
                            {
                                "timestamp": "00:05.0",
                                "sound_description": "Pronounced heavy wool coat fabric rustle.",
                                "visual_sync": "Matches <subject 1>'s right hand gripping and adjusting his trench coat lapel."
                            },
                            {
                                "timestamp": "00:07.6",
                                "sound_description": "Sharp distant hiss of vehicle tires rolling swiftly across wet asphalt.",
                                "visual_sync": "Matches bright white headlights sweeping across <subject 1>'s face."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L08_two_shot_dialogue": {
        "global_layer": {
            "context": "Period Drama, foggy cobblestone street two-shot dialogue",
            "description": "A 10-second two-segment period drama sequence opens with a slow right arc shot around a young couple embracing under an amber streetlamp on a foggy cobblestone street, then cuts cleanly to a static medium close-up of an elderly bearded man stepping forward from the watching crowd to ask a stern question. Warm amber practical streetlamp light, open misty shadow detail, and moderate depth of field preserve period wardrobe and facial emotion.",
            "aesthetics": {
                "style": "naturalistic period film cinematography",
                "contrast": "Moderate atmospheric contrast with warm glowing streetlamp highlights and soft open evening mist shadows.",
                "saturation": "Restrained period-accurate saturation featuring charcoal wool, beige trench coat, burgundy velvet, and warm amber lamp glow.",
                "color_scheme": "Muted slate evening mist warmed by golden amber streetlamp pools and rich burgundy and brown wardrobe tones.",
                "mood_atmosphere": "melancholic, tense, and intimate"
            },
            "audio_baseline": {
                "ambience": "Continuous low murmur from the watching crowd, faint ambient wind whistle, distant cobblestone footsteps, and a solo cello playing a sustained melancholic melody at a slow tempo.",
                "dialogue": {
                    "language": "English",
                    "speaker_tags": ["<subject 3>"]
                }
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Ornate dark wrought-iron vintage streetlamp glowing with warm amber lantern light in the evening fog.",
                    "shape_and_color": "Tall black cast-iron lamppost topped by a warm glowing amber glass lantern.",
                    "texture": "Textured matte wrought iron and misty warm glowing glass.",
                    "relative_size": "large vertical background landmark",
                    "position": "Standing along the cobblestone curb behind <subject 1> and <subject 2> in the upper midground.",
                    "orientation": "Upright vertical landmark."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Warm amber motivated streetlamp light diffused through thick evening fog with gentle cool ambient fill and stable exposure.",
                "direction": "High warm amber back-side light from <object 1> creating soft rim illumination on wool coats and mist.",
                "shadows": "Soft atmospheric shadows with open readable detail on faces and period fabrics.",
                "source_consistency": "Warm amber streetlamp and cool misty evening fill hold steady across both shots."
            },
            "environment_baseline": {
                "background_setting": "Foggy historic cobblestone street at dusk illuminated by <object 1>, flanked by dim stone facades and a gathered crowd of pedestrians in vintage overcoats fading into evening mist."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Young man wearing a heavy charcoal wool overcoat, holding <subject 2> in a tight emotional embrace.",
                    "position": "Centered on the foggy cobblestone street beneath <object 1>.",
                    "orientation": "Angled inward toward <subject 2> with face buried against her shoulder.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "twenties",
                        "facial_features": "Youthful features partially tucked against <subject 2>'s shoulder.",
                        "clothing": "Heavy vintage charcoal wool overcoat.",
                        "appearance_details": "Short neat dark hair illuminated softly by amber lamp glow."
                    }
                },
                {
                    "subject_id": "<subject 2>",
                    "description": "Young woman wearing a beige trench coat and a burgundy velvet cloche hat, tenderly embracing <subject 1>.",
                    "position": "Centered beside <subject 1> on the cobblestone street.",
                    "orientation": "Facing <subject 1> in a close three-quarter embrace.",
                    "visual_attributes": {
                        "gender": "female",
                        "ethnicity": "Caucasian",
                        "age_group": "twenties",
                        "facial_features": "Gentle emotional expression with eyes softly closed.",
                        "clothing": "Tailored beige trench coat and fitted burgundy velvet cloche hat.",
                        "appearance_details": "Hands gently clutching the back of <subject 1>'s heavy wool overcoat."
                    }
                },
                {
                    "subject_id": "<subject 3>",
                    "description": "Elderly man with a weathered face, prominent brows, and thick white beard, wearing a brown corduroy jacket, stepping out with stern authority.",
                    "position": "At the front edge of the misty crowd in <scene 1>, stepping into center foreground focus in the second segment.",
                    "orientation": "Facing screen-left toward <subject 1> and the camera.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "late sixties",
                        "facial_features": "Deeply weathered skin, prominent furrowed eyebrows, thick full white beard.",
                        "clothing": "Textured brown corduroy jacket over a muted wool shirt.",
                        "appearance_details": "Worn weathered gesturing right hand."
                    }
                },
                {
                    "subject_id": "<subject 4>",
                    "description": "Dense background crowd of pedestrians dressed in dark vintage overcoats watching quietly from the evening mist.",
                    "position": "Forming a loose semicircle in the misty midground and background behind the couple.",
                    "orientation": "Facing inward toward the center street.",
                    "visual_attributes": {
                        "gender": "mixed",
                        "ethnicity": "Caucasian",
                        "age_group": "adults of varied ages",
                        "facial_features": "Softly blurred faces fading into evening fog.",
                        "clothing": "Dark vintage wool overcoats, scarves, and period hats.",
                        "appearance_details": "Grouped silhouettes craning necks gently to observe."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "clean two-shot narrative pairing a slow right arc shot with a static medium close-up",
                "default_depth_of_field": "Moderate depth of field isolating the embracing couple and later <subject 3> sharply against the misty crowd.",
                "lens_focal_length": "50mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:04.5",
                        "segment_description": "In a medium wide shot executing a slow right arc beneath <object 1>, <subject 1> tightly embraces <subject 2> in the foggy cobblestone street during event 1 while <subject 4> watches quietly from the mist. Heavy wool fabric rustles as <subject 2> gently clutches <subject 1>'s coat and the couple holds a tender still embrace through the clean cut.",
                        "active_background": "Foggy cobblestone street lit by the warm amber glow of <object 1> with <subject 4> standing in softly blurred mist behind.",
                        "camera_delta": {
                            "focus": "Moderate depth of field keeps <subject 1> and <subject 2> sharply defined while <subject 4> softens into the mist.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front-Left, at Medium range and Eye-level height, looking at <subject 1> from the front-left at a 30-degree angle.",
                            "composition": "Centered medium wide framing placing the embracing couple beneath the warm halo of <object 1>.",
                            "camera_movement": {"type": "truck", "direction": "right in a slow smooth arc", "intensity": "subtle"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:04.5",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Emits a steady warm amber lantern halo through drifting evening fog.",
                                "motion_detail": "Shifts slowly in smooth parallax across the upper frame during the right arc."
                            },
                            "spatial_position": {
                                "location": "upper center-right midground",
                                "relative_size": "tall vertical landmark",
                                "orientation": "upright"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:04.5",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center midground",
                                "relative_size": "upper two-thirds of body fill central frame",
                                "orientation": "angled right embracing <subject 2>"
                            },
                            "action": {
                                "primary_action": "Holding <subject 2> tightly with his face buried in her shoulder",
                                "body_configuration": "Standing close with arms wrapped securely around <subject 2>'s shoulders, head tucked down.",
                                "motion_detail": "Tightens his embrace gently during the first two seconds and remains tenderly still through 00:04.5.",
                                "interaction": "Maintains continuous supportive embrace with <subject 2>.",
                                "facial_expression": "Emotionally relieved posture with face buried against her coat shoulder."
                            }
                        },
                        {
                            "subject_id": "<subject 2>",
                            "timestamp": "00:00.0-00:04.5",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center midground right of <subject 1>",
                                "relative_size": "upper two-thirds of body fill central frame",
                                "orientation": "angled left embracing <subject 1>"
                            },
                            "action": {
                                "primary_action": "Returning <subject 1>'s embrace while gently clutching the back of his charcoal wool coat",
                                "body_configuration": "Standing closely pressed to <subject 1>, both hands resting warmly against his upper back.",
                                "motion_detail": "Fingers softly tighten on the wool fabric from 00:00.6 to 00:02.4, holding steady through 00:04.5.",
                                "interaction": "Both hands rest continuously on the back of <subject 1>'s wool overcoat.",
                                "facial_expression": "Tender, deeply moved expression beneath her burgundy velvet cloche hat."
                            }
                        },
                        {
                            "subject_id": "<subject 4>",
                            "timestamp": "00:00.0-00:04.5",
                            "number_of_subjects": 10,
                            "spatial_position": {
                                "location": "misty background semicircle",
                                "relative_size": "medium distant silhouettes",
                                "orientation": "facing inward toward center"
                            },
                            "action": {
                                "primary_action": "Standing quietly in the evening fog and subtly craning necks to watch the embrace",
                                "body_configuration": "Clustered upright silhouettes bundled in period overcoats.",
                                "motion_detail": "Minimal quiet weight shifts and slight head turns throughout 00:00.0 to 00:04.5.",
                                "interaction": "",
                                "facial_expression": "Quiet curious observation."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:00.6-00:03.0",
                            "trigger": "<subject 1> and <subject 2> tighten their embrace in heavy wool coats.",
                            "effect_outcome": "Distinct wool fabric rustling sounds in the foreground as the couple holds steady in the warm amber mist.",
                            "physics": "Thick layered wool sleeves and lapels rub audibly during contact."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:01.0",
                                "sound_description": "Distinct rustle of heavy wool overcoats pressing together.",
                                "visual_sync": "Matches <subject 2> clutching the back of <subject 1>'s coat."
                            }
                        ]
                    }
                },
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:04.5-00:10.0",
                        "segment_description": "Cutting to a static medium close-up with moderate depth of field, <subject 3> steps forward from the edge of <subject 4> into sharp focus, furrows his prominent brows, gestures toward <subject 1> with a worn hand, and asks his stern question in event 2. He leans slightly forward and holds a firm expectant gaze through the closing frame.",
                        "active_background": "Foggy evening cobblestone street and softly blurred vintage overcoats of <subject 4> bathed in warm amber mist behind <subject 3>.",
                        "camera_delta": {
                            "focus": "Moderate depth of field holds <subject 3>'s weathered face, white beard, and gesturing hand razor sharp.",
                            "camera_position": "Relative to <subject 3>, the camera sits Front-Left, at Close-up range and Eye-level height, looking at <subject 3> from the front-left at a 20-degree angle.",
                            "composition": "Centered static medium close-up with <subject 3> stepping cleanly into the central foreground third.",
                            "camera_movement": {"type": "static", "direction": "fixed", "intensity": "steady"}
                        }
                    },
                    "objects": [],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 3>",
                            "timestamp": "00:04.5-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center foreground",
                                "relative_size": "head, shoulders, and gesturing hand fill central frame",
                                "orientation": "angled slightly screen-left toward <subject 1>"
                            },
                            "action": {
                                "primary_action": "Stepping forward into sharp focus, gesturing toward <subject 1>, and asking a firm question",
                                "body_configuration": "Sturdy upright torso leaning slightly forward, worn right hand raised in a deliberate pointing gesture.",
                                "motion_detail": "Takes one firm step forward from 00:04.5 to 00:05.4, raises his worn hand toward screen-left while speaking clearly from 00:05.6 to 00:08.9, and holds a steady questioning posture through 00:10.0.",
                                "interaction": "Directs his hand gesture and stern gaze straight toward <subject 1> off-screen left.",
                                "facial_expression": "Stern furrowed prominent brows, intense questioning eyes, firm raspy mouth articulation."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 2",
                            "timestamp_range": "00:04.5-00:09.2",
                            "trigger": "<subject 3> steps out of the crowd and raises his hand to question <subject 1>.",
                            "effect_outcome": "His firm raspy voice dominates the foreground over the muted crowd murmur while he holds a settled confrontational stance.",
                            "physics": "Footstep contacts cobblestone firmly as torso leans forward."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [
                            {
                                "timestamp": "00:05.6-00:08.9",
                                "speaker": "<subject 3>",
                                "text": "Where exactly have you been these past few weeks?",
                                "delivery": "firm, stern, raspy elderly male voice"
                            }
                        ],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:04.9",
                                "sound_description": "Firm leather shoe step striking damp cobblestone.",
                                "visual_sync": "Matches <subject 3> stepping forward into focus."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L09_fluffy_dog_stairs": {
        "global_layer": {
            "context": "Pet Comedy Video, fluffy dog descending stairs and sprinting",
            "description": "A 10-second two-segment pet comedy sequence opens with a tracking medium shot of a small fluffy brown dog carefully descending sunlit wooden stairs with a crumpled white paper towel balanced on its nose, then cuts cleanly to a wide panning shot of the same dog sprinting excitedly in circles on a living room rug as a vintage silver radio speaks. Natural warm window light, deep focus, and coherent fur motion keep the dog's gait and alert pause crisp.",
            "aesthetics": {
                "style": "natural documentary home cinematography",
                "contrast": "Low to moderate sunlit indoor contrast with open shadow detail in fluffy brown fur and warm highlights on polished wood.",
                "saturation": "Restrained natural domestic saturation highlighting warm honey wood, soft brown fur, beige rug, and glowing red radio light.",
                "color_scheme": "Warm sunlit oak, beige textiles, rich brown fur, crisp white paper towel, and brushed silver accents.",
                "mood_atmosphere": "playful, lively, and charming"
            },
            "audio_baseline": {
                "ambience": "Fast-tempo acoustic guitar melody with rapid fingerpicking and light pizzicato strings playing at a constant even dynamic level over warm indoor room tone.",
                "dialogue": {
                    "language": "English",
                    "speaker_tags": ["Radio_Voice"]
                }
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Crumpled white paper towel folded loosely flat across the bridge of <subject 1>'s black nose.",
                    "shape_and_color": "Small crinkled rectangular white paper sheet.",
                    "texture": "Soft matte embossed absorbent paper.",
                    "relative_size": "small on <subject 1>'s snout",
                    "position": "Balanced flat on top of <subject 1>'s nose in <scene 1>, absent in <scene 2>.",
                    "orientation": "Draped horizontally across the bridge of the snout."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Vintage silver tabletop radio with brushed metallic speaker grille and a small glowing red indicator light.",
                    "shape_and_color": "Compact rectangular brushed silver retro radio with dark dial face and bright red indicator LED.",
                    "texture": "Brushed satin metal casing and perforated metallic speaker grille.",
                    "relative_size": "small-to-medium background prop in <scene 2>",
                    "position": "Off-screen in <scene 1>, resting on a low oak coffee table in the midground background of <scene 2>.",
                    "orientation": "Front-facing toward the living room rug."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Warm natural diagonal sunlight streaming from off-screen windows with gentle indoor bounce fill and stable exposure.",
                "direction": "Diagonal side-front window sunlight casting warm beams across the wooden steps and fur texture.",
                "shadows": "Soft natural warm-edged shadows with full open detail across the steps and living room.",
                "source_consistency": "Natural warm daytime window light holds steady across both the staircase and adjacent living room."
            },
            "environment_baseline": {
                "background_setting": "<scene 1>: Indoor flight of polished honey-brown wooden stairs bathed in diagonal beams of window sunlight with white painted risers and wooden banister. <scene 2>: Sunlit cozy living room with a large textured beige rug, upholstered sofa, and a low oak coffee table holding <object 2> in the background."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Small fluffy brown dog with soft shaggy coat, floppy ears, and shiny black nose, moving with playful agility.",
                    "position": "Positioned mid-staircase descending step by step in <scene 1>.",
                    "orientation": "Facing forward and downward along the wooden steps.",
                    "visual_attributes": {
                        "gender": "",
                        "ethnicity": "",
                        "age_group": "young adult dog",
                        "facial_features": "Bright dark eyes peeking beneath shaggy brow fur, black nose, floppy brown ears.",
                        "clothing": "",
                        "appearance_details": "Dense fluffy warm brown coat moving in coherent fur tufts."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "clean two-shot pet coverage pairing a smooth downward stair track with a lively wide left pan",
                "default_depth_of_field": "Deep depth of field keeping <subject 1>'s paws, fluffy coat, <object 1>, and <object 2> clearly readable.",
                "lens_focal_length": "35mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:04.5",
                        "segment_description": "In a smooth medium tracking shot down <scene 1> with deep focus, <subject 1> carefully descends the sunlit wooden stairs step by step while balancing <object 1> flat on its black nose during event 1. Its head bobs gently with each clicking paw step while <object 1> remains comically balanced through the clean cut.",
                        "active_background": "<scene 1> polished wooden stairs crossed by diagonal warm sunlight beams moving steadily upward in tracking parallax.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <subject 1>'s paws, shaggy fur, and <object 1> on its nose crisp.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front-Right, at Medium range and Eye-level height, looking at <subject 1> from the front-right at a 25-degree angle.",
                            "composition": "Centered medium tracking framing <subject 1>'s complete body and paws stepping down diagonally toward lower left.",
                            "camera_movement": {"type": "dolly", "direction": "downward tracking along stairs", "intensity": "moderate"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:04.5",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Remains balanced flat across <subject 1>'s nose while bobbing softly with each step.",
                                "motion_detail": "Rises and dips gently in sync with <subject 1>'s careful descending gait while remaining securely balanced.",
                                "visible_condition": "Crumpled white paper sheet clearly resting across the black snout."
                            },
                            "spatial_position": {
                                "location": "center foreground atop <subject 1>'s nose",
                                "relative_size": "small",
                                "orientation": "flat across snout"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:04.5",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center midground stepping down stairs",
                                "relative_size": "complete dog fills about 50 percent of frame height",
                                "orientation": "angled downward toward lower screen-left"
                            },
                            "action": {
                                "primary_action": "Carefully descending four wooden steps while keeping its snout level to balance <object 1>",
                                "body_configuration": "Four-legged careful descending gait with neck held steady and head level.",
                                "motion_detail": "Places front and hind paws deliberately down step by step from 00:00.0 to 00:04.5 with gentle controlled head bobs.",
                                "interaction": "Balances <object 1> steadily atop the bridge of its nose throughout the descent.",
                                "facial_expression": "Focused careful canine concentration with closed mouth."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:00.2-00:04.3",
                            "trigger": "<subject 1> steps carefully down the polished wooden stairs with <object 1> perched on its nose.",
                            "effect_outcome": "Light rhythmic claw clicks tap on wood accompanied by subtle paper rustle while <object 1> stays balanced through the end of the segment.",
                            "physics": "Careful head stabilization counters vertical stair-step acceleration."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:00.6",
                                "sound_description": "Light rhythmic clicking of dog claws tapping polished wooden steps with soft paper towel rustle.",
                                "visual_sync": "Synchronized with <subject 1>'s descending steps."
                            }
                        ]
                    }
                },
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:04.5-00:10.0",
                        "segment_description": "Cutting to a wide left-panning shot in <scene 2> with deep focus, <subject 1> sprints excitedly in tight circles on the beige rug with its nose bare while <object 2> glows red on the background coffee table. In event 2, Radio_Voice crackles loudly from <object 2> while <subject 1>'s mouth stays completely still; <subject 1> pauses briefly with ears perked toward <object 2>, then resumes rapid joyful laps through 00:10.0.",
                        "active_background": "<scene 2> sunlit living room with textured beige rug, sofa, and oak coffee table supporting <object 2> in the background.",
                        "camera_delta": {
                            "focus": "Deep focus keeps sprinting <subject 1> in the foreground and glowing <object 2> on the coffee table clearly legible.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front, at Wide range and Eye-level height, looking at <subject 1> from the front at a 10-degree downward angle.",
                            "composition": "Wide living-room framing keeping <subject 1>'s circular sprint path centered with <object 2> anchored in upper center-left background.",
                            "camera_movement": {"type": "pan", "direction": "left following circular sprint", "intensity": "moderate"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:04.5-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Red indicator light glows steadily while emitting static-laced spoken audio.",
                                "motion_detail": "Remains completely stationary on the oak coffee table."
                            },
                            "spatial_position": {
                                "location": "upper center-left background on oak coffee table",
                                "relative_size": "small-to-medium background prop",
                                "orientation": "front-facing toward living room"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:04.5-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center foreground on beige living room rug",
                                "relative_size": "complete dog fills about 35 percent of frame height",
                                "orientation": "circling rapidly counterclockwise, briefly turning head toward <object 2>"
                            },
                            "action": {
                                "primary_action": "Sprinting in excited circles on the rug, pausing briefly with ears perked toward <object 2>, then resuming rapid laps with mouth completely still",
                                "body_configuration": "Energetic agile four-legged sprint posture transitioning to an alert planted pause and back into rapid running.",
                                "motion_detail": "Runs two brisk tight circles from 00:04.5 to 00:07.1, halts briefly at 00:07.2 with floppy ears perking up toward <object 2> until 00:08.1, then darts back into rapid laps through 00:10.0 with mouth continuously closed.",
                                "interaction": "Orients alertly toward the sound emitted from <object 2>.",
                                "facial_expression": "Excited playful eyes, perked alert ears during pause, mouth completely still throughout."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 2",
                            "timestamp_range": "00:05.2-00:08.5",
                            "trigger": "Static-laced voice of Radio_Voice projects loudly from <object 2>.",
                            "effect_outcome": "<subject 1> briefly halts its frantic circling and perks its ears toward <object 2> before darting back into joyful laps.",
                            "physics": "Abrupt paw braking compresses the rug fibers slightly during the brief halt."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [
                            {
                                "timestamp": "00:05.2-00:07.6",
                                "speaker": "Radio_Voice",
                                "text": "Hey buddy, are you running around again?",
                                "delivery": "loud friendly adult male voice filtered through crackling lo-fi radio static"
                            }
                        ],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:04.7",
                                "sound_description": "Rapid muffled thudding of dog paws sprinting across carpet paired with lively canine panting.",
                                "visual_sync": "Matches <subject 1> running fast circles on the beige rug."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L10_motorcycle_highway": {
        "global_layer": {
            "context": "Vehicle Action Video, coastal highway motorcycle speed sequence",
            "description": "A 10-second two-segment coastal highway sequence opens with a left-side medium tracking shot of a rider speeding on a vintage silver cafe racer motorcycle past an oncoming dark blue sedan, then cuts cleanly to a low-angle front-wheel tracking shot as the rider twists the throttle and a white sports car streaks past on the left. Golden-hour coastal sunlight, deep depth of field, and rapid road parallax keep vehicle geometry and chrome gleams sharp.",
            "aesthetics": {
                "style": "naturalistic automotive action cinematography",
                "contrast": "Moderate warm golden-hour contrast with long crisp road shadows, gleaming chrome accents, and open detail in leather gear.",
                "saturation": "Restrained vibrant coastal saturation pairing deep ocean blue, warm golden sunlight, silver chrome, and distressed brown leather.",
                "color_scheme": "Golden-hour amber and gradient orange-blue sky balanced with cool gray asphalt, silver metal, and deep ocean blue.",
                "mood_atmosphere": "exhilarating, sleek, and high-speed"
            },
            "audio_baseline": {
                "ambience": "Loud continuous rhythmic thrumming of a heavy motorcycle engine, fierce rushing wind, coarse asphalt tire hum, and a pulsing bass-heavy electronic synth track with driving percussion at moderate tempo.",
                "dialogue": {"language": "", "speaker_tags": []}
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Vintage silver cafe racer motorcycle with gleaming chrome tank, chrome side-mirror, spoked wheels, and thick textured rubber tires.",
                    "shape_and_color": "Sleek low-slung metallic silver motorcycle with black saddle, chrome accents, and dark textured tires.",
                    "texture": "Polished brushed aluminum, reflective chrome mirror, and coarse matte black rubber tires.",
                    "relative_size": "large dominant vehicle in center frame",
                    "position": "Traveling rapidly along the smooth gray coastal highway in center midground.",
                    "orientation": "Profile heading rapidly toward screen-right in segment 1, front-left three-quarter view heading forward in segment 2."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Dark blue four-door sedan traveling briskly in the opposite highway lane.",
                    "shape_and_color": "Low dark navy-blue sedan silhouette with tinted windows.",
                    "texture": "Glossy painted automotive metal.",
                    "relative_size": "medium distant vehicle in background lane",
                    "position": "Off-screen right in opposite background lane before zipping rapidly past toward screen-left.",
                    "orientation": "Facing screen-left in opposite lane."
                },
                {
                    "object_id": "<object 3>",
                    "description": "Sleek white aerodynamic sports car overtaking rapidly in the adjacent left highway lane.",
                    "shape_and_color": "Low sculpted glossy white coupe catching warm golden-hour surface reflections.",
                    "texture": "Polished reflective white automotive lacquer.",
                    "relative_size": "medium-to-large passing vehicle on screen-left in segment 2",
                    "position": "Off-screen rear-left in segment 1, streaking past in the left lane during segment 2.",
                    "orientation": "Traveling forward in the same direction along the left lane."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Warm directional golden-hour coastal sunlight with crisp intermittent lens flares and stable exposure.",
                "direction": "Low warm sunlight streaming from screen-right across the asphalt, leather jacket, and chrome surfaces.",
                "shadows": "Long fast-moving shadows cast leftward across the gray highway asphalt.",
                "source_consistency": "Low golden-hour sun and clear orange-to-blue evening sky hold steady across both shots."
            },
            "environment_baseline": {
                "background_setting": "Sunlit coastal asphalt highway with painted white dashed lane lines, a low stone roadside barrier, expansive deep blue ocean beyond, and a clear gradient orange-and-blue evening sky."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Adult motorcycle rider of average build wearing a matte black full-face helmet with dark tinted visor, distressed brown leather jacket, black leather gloves, and dark indigo jeans.",
                    "position": "Seated in a forward-leaning riding tuck astride <object 1>.",
                    "orientation": "Facing forward toward screen-right along the coastal highway.",
                    "visual_attributes": {
                        "gender": "unisex adult",
                        "ethnicity": "",
                        "age_group": "adult",
                        "facial_features": "Covered completely by matte black full-face helmet and dark reflective tinted visor.",
                        "clothing": "Distressed brown leather riding jacket, dark indigo denim jeans, black leather gloves.",
                        "appearance_details": "Hands firmly gripping handlebars with aerodynamic forward posture."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "high-speed parallel highway tracking transitioning from left-side profile to low front-wheel angle",
                "default_depth_of_field": "Deep depth of field preserving crisp motorcycle geometry, tire texture, and passing vehicle trajectories.",
                "lens_focal_length": "35mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:04.5",
                        "segment_description": "In a left-side medium tracking shot with deep focus, <subject 1> leans forward speeding along the coastal highway on <object 1> under warm golden-hour sunlight while <object 2> zooms past in the opposite background lane during event 1. Rapid road and ocean parallax stream past cleanly as <subject 1> shifts weight subtly and holds a steady grip through the cut.",
                        "active_background": "Smooth gray asphalt foreground, low stone coastal barrier, and deep blue ocean streaming rapidly leftward in high-speed parallax.",
                        "camera_delta": {
                            "focus": "Deep focus keeps <subject 1>, <object 1>, and the fast-moving road surface crisp.",
                            "camera_position": "Relative to <subject 1>, the camera sits Left-Profile, at Medium range and Eye-level height, looking at <subject 1> from the left side at a 90-degree angle.",
                            "composition": "Dynamic side tracking centering <subject 1> and <object 1> traveling briskly toward screen-right.",
                            "camera_movement": {"type": "truck", "direction": "right matching motorcycle speed", "intensity": "strong"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:04.5",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Cruises at sustained high speed along the coastal lane with rapidly spinning wheels.",
                                "motion_detail": "Maintains steady forward track with gleaming silver chrome and intermittent sunlight glints from 00:00.0 to 00:04.5."
                            },
                            "spatial_position": {
                                "location": "center midground",
                                "relative_size": "large dominant vehicle",
                                "orientation": "left profile heading screen-right"
                            }
                        },
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:01.8-00:03.2",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Streaks past rapidly in the opposite background lane as a crisp horizontal speed blur.",
                                "motion_detail": "Enters from right background at 00:01.8, flashes behind <object 1>, and exits screen-left by 00:03.2."
                            },
                            "spatial_position": {
                                "location": "opposite background highway lane moving right to left",
                                "relative_size": "medium distant vehicle",
                                "orientation": "heading screen-left"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:04.5",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center midground astride <object 1>",
                                "relative_size": "full seated rider fills center frame",
                                "orientation": "left profile facing screen-right"
                            },
                            "action": {
                                "primary_action": "Riding <object 1> at high speed with subtle aerodynamic weight shift and firm handlebar grip",
                                "body_configuration": "Forward-leaning cafe-racer tuck, elbows bent, black leather-gloved hands gripping handlebars.",
                                "motion_detail": "Shifts torso subtly forward at 00:01.2 while maintaining steady balanced posture through 00:04.5.",
                                "interaction": "Both gloved hands hold continuous firm control of <object 1>'s handlebars.",
                                "facial_expression": "Concealed behind matte black helmet and tinted visor."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:01.8-00:03.4",
                            "trigger": "<object 2> zooms past <object 1> in the opposite highway lane at high closing speed.",
                            "effect_outcome": "A sharp Doppler passing swoosh slices cleanly across the roaring engine noise while <object 1> tracks steadily forward.",
                            "physics": "High relative velocity produces strong acoustic Doppler pitch drop and rapid motion blur."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:02.4",
                                "sound_description": "Fast sharp Doppler swoosh of a passing car cutting through motorcycle engine roar.",
                                "visual_sync": "Matches <object 2> streaking past behind <object 1>."
                            }
                        ]
                    }
                },
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:04.5-00:10.0",
                        "segment_description": "Cutting to a low-angle front-left tracking shot near the spinning front wheel of <object 1>, painted white dashed lines blur rapidly beneath the thick rubber tire while <subject 1> twists the throttle in event 2, flashing sunlight across the chrome side-mirror. Simultaneously, <object 3> streaks past in the adjacent left lane, reflecting warm golden evening light before exiting cleanly off screen-left.",
                        "active_background": "Blurred gray highway asphalt with painted white dashed lines below and a clear gradient orange-and-blue evening sky above.",
                        "camera_delta": {
                            "focus": "Deep focus keeps the spinning front tire of <object 1>, chrome mirror gleam, <subject 1>'s helmet, and passing <object 3> sharply readable.",
                            "camera_position": "Relative to <object 1>, the camera sits Front-Left, at Close-up range and Low-angle height, looking at <object 1> from the front-left at a 35-degree upward angle.",
                            "composition": "Dynamic low-angle tracking anchoring the spinning front wheel in lower center-right, <subject 1>'s helmet in upper right, and the left lane open for <object 3>.",
                            "camera_movement": {"type": "truck", "direction": "forward maintaining fixed offset ahead-left of front wheel", "intensity": "strong"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:04.5-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Front tire spins rapidly over blurred dashed lane lines while the chrome mirror flashes a bright sun glint upon throttle adjustment.",
                                "motion_detail": "Tracks briskly forward at steady low-angle distance from 00:04.5 to 00:10.0."
                            },
                            "spatial_position": {
                                "location": "lower center-right foreground",
                                "relative_size": "dominant front wheel and fork in foreground",
                                "orientation": "front-left three-quarter view heading forward"
                            }
                        },
                        {
                            "object_id": "<object 3>",
                            "timestamp": "00:06.2-00:08.6",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Streaks past rapidly in the adjacent left lane catching warm golden reflections before exiting cleanly.",
                                "motion_detail": "Enters adjacent left lane at 00:06.2, overtakes swiftly beside <object 1>, and clears screen-left edge by 00:08.6."
                            },
                            "spatial_position": {
                                "location": "adjacent left lane sweeping past to screen-left",
                                "relative_size": "medium-to-large during overtake",
                                "orientation": "heading forward alongside then ahead"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:04.5-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "upper right midground against evening sky",
                                "relative_size": "upper torso and helmet fill upper-right third",
                                "orientation": "angled forward toward front-left camera"
                            },
                            "action": {
                                "primary_action": "Twisting the right throttle slightly to maintain brisk highway pace while keeping steady control",
                                "body_configuration": "Forward-leaning riding stance silhouetted cleanly against the orange-and-blue sky.",
                                "motion_detail": "Right gloved hand rolls throttle smoothly at 00:05.6 catching a bright sunlight glint on the chrome mirror, then holds firm through 00:10.0.",
                                "interaction": "Right gloved hand adjusts throttle grip on <object 1>.",
                                "facial_expression": "Concealed behind matte black helmet and tinted visor."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 2",
                            "timestamp_range": "00:05.6-00:08.8",
                            "trigger": "<subject 1> twists the throttle as <object 3> streaks past in the adjacent left lane.",
                            "effect_outcome": "Sunlight flashes across the chrome mirror while a second deep Doppler whoosh passes cleanly and <object 1> speeds steadily forward.",
                            "physics": "High-speed aerodynamic wake and relative motion generate a deep passing whoosh."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:07.2",
                                "sound_description": "Second slightly deeper aerodynamic Doppler whoosh as the white sports car streaks past.",
                                "visual_sync": "Matches <object 3> overtaking cleanly in the left lane."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L11_mixer_craft_macro": {
        "global_layer": {
            "context": "Culinary Craft Video, macro dough kneading and mist spray",
            "description": "A 10-second two-segment culinary macro sequence opens with a slow push-in on a stainless-steel stand mixer bowl kneading thick beige dough, then cuts cleanly to a static tight close-up of black-gloved baker's hands spraying a fine backlit water mist onto the scored sourdough loaf on a wooden board. Warm kitchen lighting, deep macro focus, and tactile audio highlight dough elasticity and floating mist droplets.",
            "aesthetics": {
                "style": "natural documentary culinary cinematography",
                "contrast": "Low to moderate warm kitchen contrast with soft open shadows and glowing backlit mist droplets.",
                "saturation": "Restrained natural culinary saturation highlighting warm beige dough, brushed silver steel, rustic wood grain, and matte black nitrile gloves.",
                "color_scheme": "Warm ivory and beige dough tones paired with cool polished stainless steel, dark granite, and honey wood.",
                "mood_atmosphere": "tactile, artisanal, and calm"
            },
            "audio_baseline": {
                "ambience": "Low rhythmic mechanical hum of an electric stand mixer in a quiet kitchen.",
                "dialogue": {"language": "", "speaker_tags": []}
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Large gleaming stainless-steel stand mixer bowl with a heavy rotating silver dough hook and fine white flour dust along its upper inner rim.",
                    "shape_and_color": "Deep polished silver metal bowl and curved chrome spiral dough hook dusted with matte white flour.",
                    "texture": "Reflective brushed stainless steel and powdery fine white flour coating.",
                    "relative_size": "dominant in center frame of <scene 1>",
                    "position": "Seated steadily on the dark granite countertop in center foreground of <scene 1>.",
                    "orientation": "Upright open bowl."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Thick elastic beige artisanal sourdough dough, kneaded inside <object 1> in <scene 1> and shaped into a scored round loaf on a flour-dusted wooden board in <scene 2>.",
                    "shape_and_color": "Plump warm beige dough mound with dusted white flour texture.",
                    "texture": "Sticky elastic gluten surface in <scene 1>; rustic flour-dusted scored dough skin in <scene 2>.",
                    "relative_size": "medium-to-large centerpiece in both shots",
                    "position": "Inside <object 1> in <scene 1>; resting centered on a rustic flour-dusted wooden cutting board in the lower foreground of <scene 2>.",
                    "orientation": "Centered upright mound / scored loaf."
                },
                {
                    "object_id": "<object 3>",
                    "description": "Clear plastic trigger spray bottle filled with water and fitted with a crisp white trigger nozzle.",
                    "shape_and_color": "Transparent cylindrical bottle holding clear water topped by a white matte plastic spray trigger.",
                    "texture": "Smooth clear plastic and matte white trigger nozzle.",
                    "relative_size": "medium in upper-right foreground of <scene 2>",
                    "position": "Off-screen in <scene 1>, held tilted downward above <object 2> in <scene 2>.",
                    "orientation": "Nozzle angled downward toward the scored top of <object 2>."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Warm soft overhead kitchen lighting with gentle ambient fill and stable exposure.",
                "direction": "Soft overhead illumination gleaming along the curved steel bowl in <scene 1>.",
                "shadows": "Soft natural shadows with open texture detail on flour and dough.",
                "source_consistency": "Warm overhead kitchen light in <scene 1>, adding a soft warm left backlight in <scene 2> that illuminates suspended water mist."
            },
            "environment_baseline": {
                "background_setting": "<scene 1>: Dark speckled granite kitchen countertop supporting <object 1> under soft warm overhead lighting. <scene 2>: Rustic flour-dusted wooden cutting board on a warm bakery workbench with soft golden backlight entering from screen-left."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Baker's hands wearing snug matte black nitrile gloves, operating <object 3> with steady controlled trigger squeezes.",
                    "position": "Off-screen in <scene 1>, entering from upper right above <object 2> in <scene 2>.",
                    "orientation": "Angled downward toward <object 2>.",
                    "visual_attributes": {
                        "gender": "",
                        "ethnicity": "",
                        "age_group": "adult",
                        "facial_features": "",
                        "clothing": "Snug matte black nitrile kitchen gloves over forearms.",
                        "appearance_details": "Clean gloved fingers positioned squarely around the white trigger nozzle of <object 3>."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "clean two-shot macro craft study pairing a slow close-up push-in with a static tight close-up",
                "default_depth_of_field": "Deep macro focus keeping rotating dough hook, dough texture, trigger nozzle, and mist droplets sharply readable.",
                "lens_focal_length": "85mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:04.0",
                        "segment_description": "In a close-up pushing in slowly on <scene 1>, the heavy silver dough hook of <object 1> rotates steadily to knead <object 2> during event 1. Sticky beige dough stretches and slaps rhythmically against the flour-dusted stainless steel inner wall before settling into one continuous turn at the clean cut.",
                        "active_background": "<scene 1> dark granite countertop softly framing the gleaming curve of <object 1>.",
                        "camera_delta": {
                            "focus": "Deep macro focus keeps the rotating dough hook, sticky <object 2>, and flour-dusted bowl rim crisp.",
                            "camera_position": "Relative to <object 1>, the camera sits Front, at Close-up range and High-angle height, looking at <object 1> from the front at a 40-degree downward angle.",
                            "composition": "Centered macro close-up filling the frame with the gleaming rim of <object 1> and churning <object 2>.",
                            "camera_movement": {"type": "dolly", "direction": "forward", "intensity": "subtle"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Silver dough hook orbits and rotates continuously while the steel bowl stays anchored firmly.",
                                "motion_detail": "Completes steady rhythmic planetary kneading rotations from 00:00.0 to 00:04.0."
                            },
                            "spatial_position": {
                                "location": "center foreground on granite countertop",
                                "relative_size": "dominant in frame",
                                "orientation": "upright bowl"
                            }
                        },
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:00.0-00:04.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Stretches, folds, and slaps rhythmically against the inner wall of <object 1> as gluten develops.",
                                "motion_detail": "Wraps around the rotating hook and slaps audibly against the metal wall in steady cycles through 00:04.0.",
                                "visible_condition": "Thick sticky beige dough mound coated lightly in flour."
                            },
                            "spatial_position": {
                                "location": "inside center of <object 1>",
                                "relative_size": "medium-to-large inside bowl",
                                "orientation": "turning continuously around hook"
                            }
                        }
                    ],
                    "alive_subjects": [],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:00.2-00:03.9",
                            "trigger": "The heavy silver dough hook inside <object 1> rotates continuously through <object 2>.",
                            "effect_outcome": "Elastic dough stretches and slaps rhythmically against the steel wall with loud wet slapping foley.",
                            "physics": "Planetary torque folds sticky dough mass against the curved steel boundary."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:00.6",
                                "sound_description": "Loud repetitive sticky slapping sound of heavy dough hitting the inner stainless-steel bowl wall.",
                                "visual_sync": "Synchronized with <object 2> slapping the side of <object 1>."
                            }
                        ]
                    }
                },
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:04.0-00:10.0",
                        "segment_description": "Cutting to a static tight close-up in <scene 2>, <subject 1> holds <object 3> above the scored sourdough loaf <object 2> and firmly squeezes the trigger twice during event 2. A fine brightly backlit mist of water sprays downward and settles gently across the flour-dusted crust while floating droplets glow softly in warm left backlight through 00:10.0.",
                        "active_background": "<scene 2> rustic flour-dusted wooden cutting board illuminated by soft warm golden backlight from screen-left.",
                        "lighting_delta": "Soft warm golden backlight from screen-left illuminates the fine suspended mist cloud and highlights flour texture on <object 2>.",
                        "camera_delta": {
                            "focus": "Deep macro focus keeps <subject 1>'s gloved hands, <object 3>, backlit mist cloud, and the scored surface of <object 2> crisp.",
                            "camera_position": "Relative to <object 2>, the camera sits Front, at Close-up range and Eye-level height, looking at <object 2> from the front at a 15-degree downward angle.",
                            "composition": "Tight static macro framing with <object 2> anchored in lower center and <subject 1> holding <object 3> in upper right.",
                            "camera_movement": {"type": "static", "direction": "fixed", "intensity": "steady"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Scored sourdough loaf surface receives a fine even sheen of water mist droplets.",
                                "motion_detail": "Rests motionless on the wooden cutting board while fine mist settles softly across its scored crust.",
                                "visible_condition": "Flour-dusted scored beige loaf gaining a subtle damp sheen across its upper surface."
                            },
                            "spatial_position": {
                                "location": "lower center foreground on wooden cutting board",
                                "relative_size": "large in lower half of frame",
                                "orientation": "upright round loaf"
                            }
                        },
                        {
                            "object_id": "<object 3>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Trigger depresses cleanly twice, emitting two fine sunlit cones of water mist.",
                                "motion_detail": "Nozzle stays poised steadily above <object 2> while trigger clicks at 00:05.0 and 00:06.8, releasing fine mist plumes that drift gently down and dissipate by 00:09.5."
                            },
                            "spatial_position": {
                                "location": "upper right foreground angled toward center",
                                "relative_size": "medium in upper right",
                                "orientation": "nozzle aimed downward left toward <object 2>"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:04.0-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "upper right foreground",
                                "relative_size": "gloved hands fill upper right third",
                                "orientation": "angled downward toward <object 2>"
                            },
                            "action": {
                                "primary_action": "Holding <object 3> steady and squeezing the white trigger nozzle twice to mist <object 2>",
                                "body_configuration": "Black nitrile-gloved right hand gripping bottle neck with index and middle fingers on trigger.",
                                "motion_detail": "Executes two crisp deliberate trigger pulls at 00:05.0 and 00:06.8, releasing cleanly and holding steady through 00:10.0.",
                                "interaction": "Maintains continuous firm grip on <object 3> throughout the misting.",
                                "facial_expression": ""
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 2",
                            "timestamp_range": "00:05.0-00:09.5",
                            "trigger": "<subject 1> firmly squeezes the white trigger nozzle of <object 3> twice.",
                            "effect_outcome": "Crisp trigger clicks release two fine luminous cones of water mist that float briefly in the warm backlight and settle gently onto <object 2>.",
                            "physics": "Pressurized nozzle atomizes water into a coherent slow-settling aerosol mist cloud."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [
                            {
                                "timestamp_range": "00:04.0-00:10.0",
                                "ambience": "Quiet artisanal bakery room tone replacing the stand mixer hum."
                            }
                        ],
                        "special_audio_events": [
                            {
                                "timestamp": "00:05.0",
                                "sound_description": "Crisp plastic click-and-squeak of a spray trigger followed immediately by a soft airy mist hiss.",
                                "visual_sync": "Matches the first trigger squeeze and backlit mist burst from <object 3>."
                            },
                            {
                                "timestamp": "00:06.8",
                                "sound_description": "Second crisp plastic trigger click and fine airy liquid mist hiss.",
                                "visual_sync": "Matches the second trigger squeeze and mist burst over <object 2>."
                            }
                        ]
                    }
                }
            ]
        }
    },

    "L12_music_producer_piano": {
        "global_layer": {
            "context": "Music Production Video, home studio beatmaking tutorial",
            "description": "A 10-second single continuous slow push-in captures a young male music producer seated in a dimly lit neon-accented home recording studio, playing rhythmic chords on a black MIDI keyboard with his right hand while gesturing toward his glowing DAW laptop and speaking enthusiastically to the camera. Motivated purple and cyan studio LEDs plus cool monitor fill, moderate depth of field, and clear hand framing keep his expression and keyboard playing sharp.",
            "aesthetics": {
                "style": "natural documentary creator studio cinematography",
                "contrast": "Moderate dim-studio contrast with open shadow detail on black clothing and protected bright highlights from the laptop screen.",
                "saturation": "Controlled modern studio saturation with rich purple and cyan wall accents and natural skin tones.",
                "color_scheme": "Dim charcoal acoustic panels washed in deep purple and neon cyan LEDs paired with cool blue-white monitor glow and warm oak desk tones.",
                "mood_atmosphere": "energetic, creative, and expressive"
            },
            "audio_baseline": {
                "ambience": "Faint steady hum of computer cooling fans in a quiet treated studio room, layered with resonant electronic piano chords and an energetic continuous male tutorial explanation.",
                "dialogue": {"language": "", "speaker_tags": []}
            },
            "objects_static": [
                {
                    "object_id": "<object 1>",
                    "description": "Sleek black MIDI keyboard controller with crisp white and black plastic piano keys resting on the solid oak desk.",
                    "shape_and_color": "Compact matte black MIDI controller with white and black keybed and subtle indicator LEDs.",
                    "texture": "Matte black chassis and smooth glossy plastic keys.",
                    "relative_size": "medium across lower foreground",
                    "position": "Resting horizontally on the solid oak desk directly in front of <subject 1>.",
                    "orientation": "Aligned parallel to the desk edge facing <subject 1>."
                },
                {
                    "object_id": "<object 2>",
                    "description": "Glowing silver open laptop displaying a vibrant colorful multi-track digital audio workstation interface.",
                    "shape_and_color": "Brushed silver aluminum laptop with luminous multi-colored timeline screen.",
                    "texture": "Anodized metallic chassis and glowing bright glass display.",
                    "relative_size": "medium in lower-left foreground behind <object 1>",
                    "position": "Positioned on the oak desk right behind <object 1> slightly toward screen-left.",
                    "orientation": "Angled toward <subject 1> and partially visible to camera."
                }
            ],
            "video_metadata": {"duration": 10.0, "aspect_ratio": "16:9"},
            "lighting_baseline": {
                "conditions": "Cool bluish key glow from <object 2>'s monitor combined with deep purple and neon cyan studio accent LEDs and stable exposure.",
                "direction": "Front-low cool monitor key light reflecting across <subject 1>'s face, backed by purple and cyan wall wash.",
                "shadows": "Soft open studio shadows retaining clear facial beard and hoodie texture.",
                "source_consistency": "Laptop screen light and purple-cyan background LEDs remain steady throughout the take."
            },
            "environment_baseline": {
                "background_setting": "Modern dimly lit home recording studio with solid oak desk in the foreground and textured gray acoustic foam panels washed in deep purple and neon cyan LED lighting along the back wall."
            },
            "alive_subjects_static": [
                {
                    "subject_id": "<subject 1>",
                    "description": "Young adult male music producer in his mid-twenties with short curly brown hair and a neatly trimmed beard, wearing a thick black cotton hoodie with a thin silver neck chain, presenting with animated enthusiasm.",
                    "position": "Seated squarely behind the oak desk in the center of the frame.",
                    "orientation": "Facing forward toward the desk and turning toward the camera.",
                    "visual_attributes": {
                        "gender": "male",
                        "ethnicity": "Caucasian",
                        "age_group": "mid-twenties",
                        "facial_features": "Short curly brown hair, neatly trimmed beard, expressive raised eyebrows, animated speaking mouth.",
                        "clothing": "Thick black cotton hoodie with a thin silver chain resting over the chest.",
                        "appearance_details": "Cool bluish monitor light gleaming softly across his cheekbones."
                    }
                }
            ],
            "camera_cinematography": {
                "overall_camera_style": "slow stabilized push-in inside a home studio",
                "default_depth_of_field": "Moderate depth of field keeping <subject 1>, his hands on <object 1>, and <object 2> crisp while acoustic foam panels softly blur.",
                "lens_focal_length": "50mm"
            }
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:10.0",
                        "segment_description": "In a slow-pushing medium close-up with moderate depth of field, <subject 1> plays a rhythmic chord pattern on <object 1> with his right hand during event 1 while turning toward the camera, gesturing enthusiastically toward <object 2> with his open left hand, and explaining the beat continuously. Clear electronic piano chords and plastic key clatter synchronize with his strokes through a settled final chord hold.",
                        "active_background": "Textured gray acoustic foam panels glowing steadily under deep purple and neon cyan LED wash.",
                        "camera_delta": {
                            "focus": "Moderate depth of field keeps <subject 1>'s animated face, right hand on <object 1>, and gesturing left hand sharply readable.",
                            "camera_position": "Relative to <subject 1>, the camera sits Front, at Close-up range and Eye-level height, looking at <subject 1> from the front at a 0-degree angle.",
                            "composition": "Centered medium close-up framing <subject 1> squarely above <object 1> with <object 2> glowing in lower-left foreground.",
                            "camera_movement": {"type": "dolly", "direction": "forward", "intensity": "subtle"}
                        }
                    },
                    "objects": [
                        {
                            "object_id": "<object 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "White plastic keys depress cleanly in rhythmic chord bursts under <subject 1>'s right hand.",
                                "motion_detail": "Keys travel crisply down and rebound on each rhythmic beat from 00:00.5 to 00:08.8, holding a final chord through 00:10.0."
                            },
                            "spatial_position": {
                                "location": "lower center foreground on oak desk",
                                "relative_size": "medium across lower frame",
                                "orientation": "horizontal facing <subject 1>"
                            }
                        },
                        {
                            "object_id": "<object 2>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_objects": 1,
                            "dynamic_state": {
                                "state_change": "Displays a luminous multi-track DAW timeline glowing steadily onto <subject 1>'s face.",
                                "motion_detail": "Remains firmly seated on the oak desk with steady glowing interface colors."
                            },
                            "spatial_position": {
                                "location": "lower-left foreground behind <object 1>",
                                "relative_size": "medium within lower left",
                                "orientation": "angled toward <subject 1>"
                            }
                        }
                    ],
                    "alive_subjects": [
                        {
                            "subject_id": "<subject 1>",
                            "timestamp": "00:00.0-00:10.0",
                            "number_of_subjects": 1,
                            "spatial_position": {
                                "location": "center foreground behind oak desk",
                                "relative_size": "head, torso, and hands fill central frame",
                                "orientation": "facing camera directly"
                            },
                            "action": {
                                "primary_action": "Pressing rhythmic chords on <object 1> with his right hand while gesturing toward <object 2> and speaking enthusiastically to the camera",
                                "body_configuration": "Seated upright behind the oak desk, right forearm positioned over <object 1>, left hand raised beside <object 2>.",
                                "motion_detail": "Right hand strikes three clear rhythmic chord phrases between 00:00.5 and 00:08.8 and holds a settled final chord through 00:10.0; left hand opens toward <object 2> with animated explanatory gestures while lips move rapidly throughout.",
                                "interaction": "Right fingers press firmly onto the white keys of <object 1> while left hand gestures clearly toward <object 2>.",
                                "facial_expression": "Animated enthusiastic expression with raised eyebrows, engaging eye contact, and rapid lively speech motion."
                            }
                        }
                    ],
                    "text_render": [],
                    "causal_events": [
                        {
                            "event_id": "event 1",
                            "timestamp_range": "00:00.5-00:09.2",
                            "trigger": "<subject 1> firmly presses rhythmic chord patterns on the white plastic keys of <object 1>.",
                            "effect_outcome": "Loud resonant electronic piano chords and crisp plastic key clatter sound in sync with his finger strokes while he explains the beat enthusiastically.",
                            "physics": "Key depression triggers mechanical plastic click and immediate synthesized chord onset."
                        }
                    ],
                    "audio": {
                        "dialogue_lines": [],
                        "ambience_deltas": [],
                        "special_audio_events": [
                            {
                                "timestamp": "00:00.6",
                                "sound_description": "Resonant electronic piano chord attack paired with crisp plastic clatter of MIDI keys.",
                                "visual_sync": "Matches <subject 1>'s right hand pressing the first chord on <object 1>."
                            },
                            {
                                "timestamp": "00:04.5",
                                "sound_description": "Second bright electronic piano chord phrase with tactile plastic key clicks.",
                                "visual_sync": "Matches <subject 1>'s rhythmic chord progression on <object 1>."
                            }
                        ]
                    }
                }
            ]
        }
    }
}

NEG_RE = re.compile(r"\b(not|no|without|never|none|nothing|don't|doesn't|didn't|won't|can't|cannot)\b", re.IGNORECASE)


def find_negations(obj, path="") -> list[tuple[str, str]]:
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            # Skip verbatim user dialogue & visible text fields
            if k == "text" and ("dialogue_lines" in path or "text_render" in path):
                continue
            found.extend(find_negations(v, f"{path}.{k}" if path else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(find_negations(v, f"{path}[{i}]"))
    elif isinstance(obj, str):
        m = NEG_RE.findall(obj)
        if m:
            found.append((path, f"{m} in {obj!r}"))
    return found


def main() -> int:
    src = json.loads(SRC_PATH.read_text(encoding="utf-8"))
    CAPTIONS_DIR.mkdir(parents=True, exist_ok=True)

    out_prompts = []
    all_ok = True
    for item in src["prompts"]:
        pid = item["id"]
        cap = CAPTIONS[pid]
        task, errors, notes = check_caption.check(cap, "t2v")
        negs = find_negations(cap)
        md = prepare_prompt(json.dumps(cap, ensure_ascii=False))
        word_count = len(md.split())

        if errors or negs:
            all_ok = False
            print(f"[FAIL] {pid}: errors={errors} negs={negs}")
        else:
            print(f"[PASS] {pid}: task={task}, segments={len(cap['dynamic_layer']['timeline_segments'])}, md_words={word_count}, notes={notes}")

        # Save standalone caption json
        (CAPTIONS_DIR / f"{pid}.json").write_text(json.dumps(cap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        new_item = dict(item)
        new_item["source_h3_prompt"] = item["prompt"]
        new_item["prompt"] = json.dumps(cap, ensure_ascii=False)
        new_item["prompt_format"] = "magi2_official_t2v_json"
        new_item["caption_file"] = f"prompts/magi2_captions/{pid}.json"
        new_item["rubric"] = (
            f"Official MAGI-2 t2v JSON caption (check_caption.py verified, 10.0s, derived from line {item['source_lineno']}). "
            "Rendered to native SandAI Markdown via prepare_prompt()."
        )
        out_prompts.append(new_item)

    if not all_ok:
        return 1

    out_suite = dict(src)
    out_suite["suite_name"] = "MAGI-2 Official Native JSON Caption Benchmark (12 Scenarios)"
    out_suite["version"] = "3.0"
    out_suite["description"] = (
        "12 curated held-out MAGI-2 scenarios compiled strictly into SandAI's official t2v JSON caption schema "
        "(100% verified by check_caption.py, zero descriptive negations, exact verbatim dialogue/text preserved, "
        "10.0s contiguous timelines). Automatically rendered to official Markdown via prepare_prompt()."
    )
    out_suite["prompts"] = out_prompts
    OUT_PATH.write_text(json.dumps(out_suite, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {len(out_prompts)} verified MAGI-2 captions to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
