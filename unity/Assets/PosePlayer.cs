using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using System.IO;
using Newtonsoft.Json;

[System.Serializable]
public class Joint
{
    public float x;
    public float y;
    public float z;
}

public class PosePlayer : MonoBehaviour
{
    public float frameRate = 30f;
    public float scale = 2f;

    private List<Joint[]> frames = new List<Joint[]>();
    private int currentFrame = 0;

    void Start()
    {
        LoadPose();
        InvokeRepeating("PlayFrame", 0f, 1f / frameRate);
    }

    void LoadPose()
    {
        string path = Path.Combine(Application.streamingAssetsPath, "generated_pose.json");

        string json = File.ReadAllText(path);

        frames = JsonConvert.DeserializeObject<List<Joint[]>>(json);

        Debug.Log("Frames loaded: " + frames.Count);
    }

    void PlayFrame()
    {
        if (frames.Count == 0) return;

        Joint[] joints = frames[currentFrame];

        int[,] bones = new int[,] {
    {11,13},{13,15},   // left arm
    {12,14},{14,16},   // right arm
    {23,25},{25,27},   // left leg
    {24,26},{26,28},   // right leg
    {11,12},           // shoulders
    {23,24},           // hips
    {11,23},{12,24}    // torso
};

        for (int i = 0; i < bones.GetLength(0); i++)
        {
            Vector3 a = new Vector3(
                joints[bones[i, 0]].x,
                joints[bones[i, 0]].y,
                joints[bones[i, 0]].z
            ) * scale;

            Vector3 b = new Vector3(
                joints[bones[i, 1]].x,
                joints[bones[i, 1]].y,
                joints[bones[i, 1]].z
            ) * scale;

            Debug.DrawLine(a, b, Color.green);
        }

        currentFrame++;
        if (currentFrame >= frames.Count)
            currentFrame = 0;
    }
}