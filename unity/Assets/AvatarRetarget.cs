using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using Newtonsoft.Json;

public class AvatarRetarget : MonoBehaviour
{
    public GameObject avatar;
    public float frameRate = 25f;
    public float scale = 100f;

    private List<Joint[]> frames = new List<Joint[]>();
    private Coroutine playbackCoroutine;

    // ── Bones ─────────────────────────────────────────
    private Transform leftUpperArm, leftLowerArm;
    private Transform rightUpperArm, rightLowerArm;
    private Transform leftHand, rightHand;
    private Transform leftIndex1, leftIndex2, leftIndex3;
    private Transform rightIndex1, rightIndex2, rightIndex3;
    private Transform leftThumb1, leftThumb2, leftThumb3;
    private Transform leftMiddle1, leftMiddle2, leftMiddle3;
    private Transform leftRing1, leftRing2, leftRing3;
    private Transform leftPinky1, leftPinky2, leftPinky3;
    private Transform rightThumb1, rightThumb2, rightThumb3;
    private Transform rightMiddle1, rightMiddle2, rightMiddle3;
    private Transform rightRing1, rightRing2, rightRing3;
    private Transform rightPinky1, rightPinky2, rightPinky3;

    void Start()
    {
        CacheBones();
    }

    // ── Called by Flutter via postMessage ─────────────

    public void ReceiveFrames(string json)
    {
        Debug.Log("[AvatarRetarget] Received frames from Flutter.");
        try
        {
            frames = JsonConvert.DeserializeObject<List<Joint[]>>(json);
            Debug.Log($"[AvatarRetarget] Parsed {frames.Count} frames.");

            // Stop any existing playback and start new
            if (playbackCoroutine != null)
                StopCoroutine(playbackCoroutine);
            playbackCoroutine = StartCoroutine(PlayFrames());
        }
        catch (System.Exception e)
        {
            Debug.LogError("[AvatarRetarget] Failed to parse frames: " + e.Message);
        }
    }

    IEnumerator PlayFrames()
    {
        float delay = 1f / frameRate;
        Debug.Log($"[AvatarRetarget] Playing {frames.Count} frames at {frameRate}fps.");

        foreach (var frame in frames)
        {
            ApplyPose(frame);
            yield return new WaitForSeconds(delay);
        }

        Debug.Log("[AvatarRetarget] Playback complete.");
    }

    // ── Pose Application ──────────────────────────────

    void ApplyPose(Joint[] j)
    {
        int L = 33, R = 54;

        RotateBone(leftUpperArm, Get(j, 11), Get(j, 13));
        RotateBone(leftLowerArm, Get(j, 13), Get(j, 15));
        RotateBone(rightUpperArm, Get(j, 12), Get(j, 14));
        RotateBone(rightLowerArm, Get(j, 14), Get(j, 16));

        RotateBone(leftHand, Get(j, L + 5), Get(j, L + 0));
        RotateBone(rightHand, Get(j, R + 0), Get(j, R + 5));

        RotateBone(leftIndex1, Get(j, L + 6), Get(j, L + 5));
        RotateBone(leftIndex2, Get(j, L + 7), Get(j, L + 6));
        RotateBone(leftIndex3, Get(j, L + 8), Get(j, L + 7));
        RotateBone(leftThumb1, Get(j, L + 3), Get(j, L + 2));
        RotateBone(leftThumb2, Get(j, L + 4), Get(j, L + 3));
        RotateBone(leftMiddle1, Get(j, L + 10), Get(j, L + 9));
        RotateBone(leftMiddle2, Get(j, L + 11), Get(j, L + 10));
        RotateBone(leftMiddle3, Get(j, L + 12), Get(j, L + 11));
        RotateBone(leftRing1, Get(j, L + 14), Get(j, L + 13));
        RotateBone(leftRing2, Get(j, L + 15), Get(j, L + 14));
        RotateBone(leftRing3, Get(j, L + 16), Get(j, L + 15));
        RotateBone(leftPinky1, Get(j, L + 18), Get(j, L + 17));
        RotateBone(leftPinky2, Get(j, L + 19), Get(j, L + 18));
        RotateBone(leftPinky3, Get(j, L + 20), Get(j, L + 19));

        RotateBone(rightIndex1, Get(j, R + 5), Get(j, R + 6));
        RotateBone(rightIndex2, Get(j, R + 6), Get(j, R + 7));
        RotateBone(rightIndex3, Get(j, R + 7), Get(j, R + 8));
        RotateBone(rightThumb1, Get(j, R + 2), Get(j, R + 3));
        RotateBone(rightThumb2, Get(j, R + 3), Get(j, R + 4));
        RotateBone(rightMiddle1, Get(j, R + 9), Get(j, R + 10));
        RotateBone(rightMiddle2, Get(j, R + 10), Get(j, R + 11));
        RotateBone(rightMiddle3, Get(j, R + 11), Get(j, R + 12));
        RotateBone(rightRing1, Get(j, R + 13), Get(j, R + 14));
        RotateBone(rightRing2, Get(j, R + 14), Get(j, R + 15));
        RotateBone(rightRing3, Get(j, R + 15), Get(j, R + 16));
        RotateBone(rightPinky1, Get(j, R + 17), Get(j, R + 18));
        RotateBone(rightPinky2, Get(j, R + 18), Get(j, R + 19));
        RotateBone(rightPinky3, Get(j, R + 19), Get(j, R + 20));
    }

    void CacheBones()
    {
        Animator anim = avatar.GetComponent<Animator>();
        leftUpperArm = anim.GetBoneTransform(HumanBodyBones.LeftUpperArm);
        leftLowerArm = anim.GetBoneTransform(HumanBodyBones.LeftLowerArm);
        rightUpperArm = anim.GetBoneTransform(HumanBodyBones.RightUpperArm);
        rightLowerArm = anim.GetBoneTransform(HumanBodyBones.RightLowerArm);
        leftHand = anim.GetBoneTransform(HumanBodyBones.LeftHand);
        rightHand = anim.GetBoneTransform(HumanBodyBones.RightHand);
        leftIndex1 = anim.GetBoneTransform(HumanBodyBones.LeftIndexProximal);
        leftIndex2 = anim.GetBoneTransform(HumanBodyBones.LeftIndexIntermediate);
        leftIndex3 = anim.GetBoneTransform(HumanBodyBones.LeftIndexDistal);
        rightIndex1 = anim.GetBoneTransform(HumanBodyBones.RightIndexProximal);
        rightIndex2 = anim.GetBoneTransform(HumanBodyBones.RightIndexIntermediate);
        rightIndex3 = anim.GetBoneTransform(HumanBodyBones.RightIndexDistal);
        leftThumb1 = anim.GetBoneTransform(HumanBodyBones.LeftThumbProximal);
        leftThumb2 = anim.GetBoneTransform(HumanBodyBones.LeftThumbIntermediate);
        leftThumb3 = anim.GetBoneTransform(HumanBodyBones.LeftThumbDistal);
        rightThumb1 = anim.GetBoneTransform(HumanBodyBones.RightThumbProximal);
        rightThumb2 = anim.GetBoneTransform(HumanBodyBones.RightThumbIntermediate);
        rightThumb3 = anim.GetBoneTransform(HumanBodyBones.RightThumbDistal);
        leftMiddle1 = anim.GetBoneTransform(HumanBodyBones.LeftMiddleProximal);
        leftMiddle2 = anim.GetBoneTransform(HumanBodyBones.LeftMiddleIntermediate);
        leftMiddle3 = anim.GetBoneTransform(HumanBodyBones.LeftMiddleDistal);
        rightMiddle1 = anim.GetBoneTransform(HumanBodyBones.RightMiddleProximal);
        rightMiddle2 = anim.GetBoneTransform(HumanBodyBones.RightMiddleIntermediate);
        rightMiddle3 = anim.GetBoneTransform(HumanBodyBones.RightMiddleDistal);
        leftRing1 = anim.GetBoneTransform(HumanBodyBones.LeftRingProximal);
        leftRing2 = anim.GetBoneTransform(HumanBodyBones.LeftRingIntermediate);
        leftRing3 = anim.GetBoneTransform(HumanBodyBones.LeftRingDistal);
        rightRing1 = anim.GetBoneTransform(HumanBodyBones.RightRingProximal);
        rightRing2 = anim.GetBoneTransform(HumanBodyBones.RightRingIntermediate);
        rightRing3 = anim.GetBoneTransform(HumanBodyBones.RightRingDistal);
        leftPinky1 = anim.GetBoneTransform(HumanBodyBones.LeftLittleProximal);
        leftPinky2 = anim.GetBoneTransform(HumanBodyBones.LeftLittleIntermediate);
        leftPinky3 = anim.GetBoneTransform(HumanBodyBones.LeftLittleDistal);
        rightPinky1 = anim.GetBoneTransform(HumanBodyBones.RightLittleProximal);
        rightPinky2 = anim.GetBoneTransform(HumanBodyBones.RightLittleIntermediate);
        rightPinky3 = anim.GetBoneTransform(HumanBodyBones.RightLittleDistal);
    }

    Vector3 Get(Joint[] j, int i) =>
        new Vector3(j[i].x, j[i].y, j[i].z) * scale;

    void RotateBone(Transform bone, Vector3 start, Vector3 end)
    {
        if (bone == null) return;
        Vector3 dir = (end - start).normalized;
        if (dir == Vector3.zero) return;
        Vector3 boneDir = bone.TransformDirection(Vector3.down);
        Quaternion rot = Quaternion.FromToRotation(boneDir, dir);
        bone.rotation = Quaternion.Slerp(bone.rotation, rot * bone.rotation, 0.5f);
    }
}
